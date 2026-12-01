"""Deterministic policy playback to video and RGB/perception keyframe panels."""
import argparse
from pathlib import Path

import cv2
from PIL import Image,ImageDraw

from workflow import (configure_backend,load_bound_model,new_run_directory,run_evaluation,
                      write_evaluation,write_json,print_evaluation_summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--device',choices=['cpu','cuda','cuda:0','auto'],default='cpu')
    parser.add_argument('--render-backend',choices=['egl','osmesa','glfw'])
    parser.add_argument('--frame-every',type=int,default=100)
    parser.add_argument('--video-format',choices=['avi','mp4'],default='avi')
    parser.add_argument('--no-video',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.frame_every<1:parser.error('--frame-every must be positive')
    configure_backend(args.render_backend)
    model,config=load_bound_model(args.model,args.config,args.device)
    directory=new_run_directory(args.output,'play');write_json(directory/'config.json',config)
    seeds=args.seeds or config['evaluation']['seeds'][:1]
    writers={};panels={};frame_counts={}

    def frame_hook(env,seed,step,info,done):
        from perception import diagnostic_panel
        rgb=env.render()
        if seed not in panels:
            panels[seed]=[];frame_counts[seed]=0
            if not args.no_video:
                code='MJPG' if args.video_format=='avi' else 'mp4v'
                writer=cv2.VideoWriter(str(directory/f'seed_{seed}.{args.video_format}'),
                    cv2.VideoWriter_fourcc(*code),config['environment']['env']['control_freq'],(rgb.shape[1],rgb.shape[0]))
                if not writer.isOpened():raise RuntimeError('Video encoder unavailable; use --no-video for keyframes only')
                writers[seed]=writer
        if seed in writers:writers[seed].write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));frame_counts[seed]+=1
        if step==0 or step%args.frame_every==0 or done:
            image=Image.fromarray(diagnostic_panel(rgb,env.last_vision))
            tile=Image.new('RGB',(image.width,image.height+25),'white');tile.paste(image,(0,25))
            label=f'seed={seed} pure_task_step={step} RGB / classes / memory / known'
            ImageDraw.Draw(tile).text((5,5),label,fill='black');panels[seed].append(tile)

    try:report=run_evaluation(model,config['environment'],seeds,frame_hook=frame_hook)
    finally:
        for writer in writers.values():writer.release()
    for seed,images in panels.items():
        canvas=Image.new('RGB',(images[0].width,sum(im.height for im in images)),'white');y=0
        for image in images:canvas.paste(image,(0,y));y+=image.height
        canvas.save(directory/f'seed_{seed}_keyframes.png')
    report.update(binding_verified=config['binding_verified'],video_frames=frame_counts,video_fps=20)
    write_evaluation(directory,report)
    print_evaluation_summary(report['summary'])
    for seed in panels:
        if seed in writers:print('[回放视频]',directory/f'seed_{seed}.{args.video_format}',flush=True)
        print('[回放关键帧]',directory/f'seed_{seed}_keyframes.png',flush=True)
    print('PLAYBACK_DIRECTORY',directory,flush=True)


if __name__=='__main__':main()
