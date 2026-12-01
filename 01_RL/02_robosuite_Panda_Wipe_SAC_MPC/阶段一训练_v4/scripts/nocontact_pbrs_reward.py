"""v4: retain v3 PBRS, remove only the native contact and press subsidies."""
import math

from pbrs_reward import PBRSRewardWrapper

NO_CONTACT_SETTINGS = {'components': ['contact', 'press'], 'retention': 0.0}


class NoContactPBRSRewardWrapper(PBRSRewardWrapper):
    """Reuse v3's single reward call, potential, terminals and attribute forwarding.

    Running sums are diagnostics only. No history gate, changed observation,
    modified native reward state, extra renderer call or execution intervention.
    """
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.contact_removed_return = self.press_removed_return = 0.0
        return obs, info

    def step(self, action):
        obs, pbrs_reward, terminated, truncated, info = super().step(action)
        native_parts = info['reward_components_native']
        contact, press = native_parts['contact'], native_parts['press']
        if contact < 0 or press < 0:
            raise RuntimeError('Frozen native contact/press contract requires nonnegative components')
        parts = dict(info['reward_components_corrected'])
        parts['contact'] = parts['press'] = 0.0
        corrected = float(info['reward_native'] - info['reward_distance_native']
                          - contact - press + info['reward_distance_pbrs'])
        error = math.fsum(parts.values()) - corrected
        if not math.isfinite(corrected) or abs(error) > self.reward_config['sum_atol'] + self.reward_config['sum_rtol'] * abs(corrected):
            raise RuntimeError('No-contact PBRS reward conservation failed')
        self.corrected_return += corrected - pbrs_reward
        self.contact_removed_return += contact
        self.press_removed_return += press
        info.update(reward_corrected=corrected, reward_components_corrected=parts,
                    reward_corrected_component_sum_error=error,
                    reward_contact_removed=contact, reward_press_removed=press,
                    reward_contact_press_removed=contact + press,
                    cumulative_contact_removed=self.contact_removed_return,
                    cumulative_press_removed=self.press_removed_return,
                    cumulative_contact_press_removed=self.contact_removed_return + self.press_removed_return,
                    cumulative_return_corrected=self.corrected_return,
                    cumulative_return=self.corrected_return)
        return obs, corrected, terminated, truncated, info
