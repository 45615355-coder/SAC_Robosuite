"""Shared episode statistics for training, evaluation and playback; never policy inputs."""
from collections import Counter
import time

import gymnasium as gym
import numpy as np

FORCE_BINS = [0., 1., 5., 10., 20., 30., 60., 90., 150., float('inf')]


def distribution(values):
    if not values:
        return {'count': 0, 'mean': None, 'std': None, 'p50': None, 'p95': None, 'max': None,
                'histogram_counts': [0] * (len(FORCE_BINS)-1)}
    x = np.asarray(values, float)
    return {'count': len(x), 'mean': float(x.mean()), 'std': float(x.std()),
            'p50': float(np.quantile(x, .5)), 'p95': float(np.quantile(x, .95)), 'max': float(x.max()),
            'histogram_counts': np.histogram(x, FORCE_BINS)[0].tolist()}


class EpisodeMetrics:
    def __init__(self, seed=None, initialization=None):
        self.seed, self.initialization = seed, initialization or {}
        self.rows = []
        self.total_reward = 0.

    def update(self, reward, info):
        self.rows.append(info)
        self.total_reward += float(reward)

    def finish(self):
        if not self.rows:
            raise ValueError('Cannot summarize an empty episode')
        rows, last = self.rows, self.rows[-1]
        contacts = [r for r in rows if r['force_contact_debiased']]
        result = {'seed': self.seed, 'success': bool(last['is_success']),
                  'final_true_wiped_ratio': float(last['truth_wiped_ratio']),
                  'visual_remaining_ratio': float(last['vision_remaining_ratio']),
                  'task_steps': len(rows), 'task_seconds': float(last['task_time_seconds']),
                  'end_reason': last['termination_reason'], 'total_reward': self.total_reward,
                  'mean_action_change': float(np.mean([r['action_change_norm'] for r in rows])),
                  'max_orientation_error_rad': max(r['orientation_error_rad'] for r in rows),
                  'mean_translation_tracking_error_m': float(np.mean([r['translation_tracking_error_m'] for r in rows])),
                  'tool_valid_fraction': float(np.mean([r['vision_tool_valid'] for r in rows])),
                  'max_stagnant_steps': max(r['stagnant_steps'] for r in rows),
                  'stationary_press_steps': sum(bool(r['force_contact_debiased'] and np.linalg.norm(r['executed_delta_m']) < .0005) for r in rows),
                  'control_sample_hz': rows[0]['force_control_sample_hz'],
                  'physics_sample_hz': rows[0]['force_physics_sample_hz'],
                  'contact_steps': len(contacts), 'initialization': self.initialization,
                  'pressure_histogram_edges_N': [0, 1, 5, 10, 20, 30, 60, 90, 150, 'inf']}
        for kind in ['raw', 'debiased']:
            values = [r[f'force_control_norm_{kind}_N'] for r in rows]
            contact_values = [r[f'force_control_norm_{kind}_N'] for r in contacts]
            physics = [r[f'force_physics_peak_{kind}_N'] for r in rows if r[f'force_physics_peak_{kind}_N'] is not None]
            result[f'peak_force_control_{kind}_N'] = max(values)
            result[f'peak_force_physics_{kind}_N'] = max(physics) if physics else None
            result[f'mean_contact_force_{kind}_N'] = float(np.mean(contact_values)) if contact_values else None
            result[f'force_over_30N_fraction_{kind}'] = float(np.mean(np.array(values) > 30))
            result[f'force_over_60N_fraction_{kind}'] = float(np.mean(np.array(values) > 60))
            result[f'pressure_distribution_{kind}'] = distribution(contact_values)
        if 'reward_native' in last and 'reward_distance_pbrs' not in last:
            result.update(total_reward_native=float(sum(r['reward_native'] for r in rows)),
                          total_reward_corrected=self.total_reward,
                          total_static_reward_removed=float(sum(r['reward_static_removed'] for r in rows)),
                          stall_reward_active_steps=sum(bool(r['reward_stall_active']) for r in rows),
                          max_reward_component_sum_error=max(abs(r['reward_component_sum_error']) for r in rows),
                          reward_components_native={k:float(sum(r['reward_components_native'][k] for r in rows)) for k in last['reward_components_native']},
                          reward_components_corrected={k:float(sum(r['reward_components_corrected'][k] for r in rows)) for k in last['reward_components_corrected']})
        if 'reward_distance_pbrs' in last:
            result.update(total_reward_native=float(sum(r['reward_native'] for r in rows)),
                          total_reward_corrected=self.total_reward,
                          total_distance_reward_native=float(sum(r['reward_distance_native'] for r in rows)),
                          total_distance_reward_pbrs=float(sum(r['reward_distance_pbrs'] for r in rows)),
                          discounted_distance_reward_pbrs=float(sum(r['reward_pbrs_gamma']**i*r['reward_distance_pbrs'] for i,r in enumerate(rows))),
                          pbrs_phi_initial=rows[0]['reward_pbrs_phi_before'],
                          pbrs_phi_final_state=last['reward_pbrs_phi_after_state'],
                          pbrs_phi_final_effective=last['reward_pbrs_phi_after_effective'],
                          pbrs_gamma=last['reward_pbrs_gamma'],pbrs_k=last['reward_pbrs_k'],
                          pbrs_absorbing_steps=sum(r['reward_pbrs_absorbing'] for r in rows),
                          max_reward_component_sum_error=max(abs(r['reward_component_sum_error']) for r in rows),
                          max_corrected_reward_component_sum_error=max(abs(r['reward_corrected_component_sum_error']) for r in rows),
                          reward_components_native={k:float(sum(r['reward_components_native'][k] for r in rows)) for k in last['reward_components_native']},
                          reward_components_corrected={k:float(sum(r['reward_components_corrected'][k] for r in rows)) for k in last['reward_components_corrected']})
            telescoped=self.rows[-1]['reward_pbrs_k']*(last['reward_pbrs_gamma']**len(rows)*last['reward_pbrs_phi_after_effective']-rows[0]['reward_pbrs_phi_before'])
            result['pbrs_telescoping_error']=float(result['discounted_distance_reward_pbrs']-telescoped)
        if 'reward_contact_removed' in last:
            result.update(total_contact_reward_removed=float(sum(r['reward_contact_removed'] for r in rows)),
                          total_press_reward_removed=float(sum(r['reward_press_removed'] for r in rows)),
                          total_contact_press_reward_removed=float(sum(r['reward_contact_press_removed'] for r in rows)))
        return result


def summarize(episodes):
    if not episodes:
        raise ValueError('No evaluation episodes')
    result = {'episodes': len(episodes), 'success_rate': float(np.mean([e['success'] for e in episodes])),
              'mean_final_true_wiped_ratio': float(np.mean([e['final_true_wiped_ratio'] for e in episodes])),
              'mean_visual_remaining_ratio': float(np.mean([e['visual_remaining_ratio'] for e in episodes])),
              'mean_task_steps': float(np.mean([e['task_steps'] for e in episodes])),
              'mean_task_seconds': float(np.mean([e['task_seconds'] for e in episodes])),
              'mean_total_reward': float(np.mean([e['total_reward'] for e in episodes])),
              'mean_action_change': float(np.average([e['mean_action_change'] for e in episodes], weights=[e['task_steps'] for e in episodes])),
              'end_reasons': dict(Counter(e['end_reason'] for e in episodes)),
              'contact_definition': 'debiased control-step force norm > configured contact threshold; default 1 N',
              'pressure_histogram_edges_N': episodes[0]['pressure_histogram_edges_N']}
    for kind in ['raw', 'debiased']:
        for rate in ['control', 'physics']:
            v = [e[f'peak_force_{rate}_{kind}_N'] for e in episodes if e[f'peak_force_{rate}_{kind}_N'] is not None]
            result[f'max_force_{rate}_{kind}_N'] = max(v) if v else None
        contacts = [e for e in episodes if e['contact_steps']]
        result[f'mean_contact_force_{kind}_N'] = float(np.average([e[f'mean_contact_force_{kind}_N'] for e in contacts], weights=[e['contact_steps'] for e in contacts])) if contacts else None
        for threshold in [30, 60]:
            result[f'force_over_{threshold}N_fraction_{kind}'] = float(np.average([e[f'force_over_{threshold}N_fraction_{kind}'] for e in episodes], weights=[e['task_steps'] for e in episodes]))
        result[f'pressure_histogram_counts_{kind}'] = np.sum([e[f'pressure_distribution_{kind}']['histogram_counts'] for e in episodes], axis=0).tolist()
    if all('total_reward_native' in e and 'total_static_reward_removed' in e for e in episodes):
        for key in ['total_reward_native','total_reward_corrected','total_static_reward_removed','stall_reward_active_steps']:
            result['mean_'+key]=float(np.mean([e[key] for e in episodes]))
        result['max_reward_component_sum_error']=max(e['max_reward_component_sum_error'] for e in episodes)
    if all('total_distance_reward_pbrs' in e for e in episodes):
        for key in ['total_reward_native','total_reward_corrected','total_distance_reward_native','total_distance_reward_pbrs',
                    'discounted_distance_reward_pbrs','pbrs_absorbing_steps']:
            result['mean_'+key]=float(np.mean([e[key] for e in episodes]))
        for key in ['max_reward_component_sum_error','max_corrected_reward_component_sum_error']:
            result[key]=max(e[key] for e in episodes)
        result['max_pbrs_telescoping_abs_error']=max(abs(e['pbrs_telescoping_error']) for e in episodes)
    if all('total_contact_reward_removed' in e for e in episodes):
        for key in ['total_contact_reward_removed','total_press_reward_removed','total_contact_press_reward_removed']:
            result['mean_'+key]=float(np.mean([e[key] for e in episodes]))
    return result


class EpisodeStatisticsWrapper(gym.Wrapper):
    """Worker-local episode accumulation and reset counters, exposed through VecEnv get_attr."""
    def __init__(self, env):
        super().__init__(env)
        self.reset_count, self.reset_seconds_total = 0, 0.
        self.last_reset_ms = None

    def reset(self, **kwargs):
        start = time.perf_counter()
        obs, info = self.env.reset(**kwargs)
        elapsed = time.perf_counter()-start
        self.reset_count += 1
        self.reset_seconds_total += elapsed
        self.last_reset_ms = elapsed*1000
        try:
            from OpenGL.GL import GL_RENDERER,glGetString
            value=glGetString(GL_RENDERER)
            self.opengl_renderer=value.decode() if value else 'unavailable'
        except Exception:self.opengl_renderer='unavailable'
        self.metrics = EpisodeMetrics(info['initialization']['seed'], info['initialization'])
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self.metrics.update(reward, info)
        if term or trunc:
            info['episode_metrics'] = self.metrics.finish()
        return obs, reward, term, trunc, info
