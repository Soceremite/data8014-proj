import yaml, torch
from pathlib import Path
from scripts import run_exp as runner
torch.set_num_threads(2)
root=Path(__file__).parent / 'runs'
original=runner._instantiate_model_from_cfg
def zero_head(*args,**kwargs):
    model=original(*args,**kwargs)
    with torch.no_grad():
        for p in model.backbone.out_proj.parameters(): p.zero_()
    return model
for name in ('gauss','zero','nongauss','linear'):
    runner._instantiate_model_from_cfg=zero_head if name=='zero' else original
    suffix={'zero':'gauss','linear':'gauss_m1_adam'}.get(name,name)
    cfg=yaml.safe_load(Path(f'configs/pilot_exp1_{suffix}.yaml').read_text())
    cfg['optim']['total_steps']=1000 if name in ('gauss','zero') else 200
    cfg['logging'].update(save_checkpoints=False,save_resume_state=False,probe_steps=[0,cfg['optim']['total_steps']], early_log_phases=[[1000,10]])
    cfg['probe']['enabled']=False
    cfg['eval']['run_nonlinear_residual']=False
    for seed in range(101,106):
        print(name,seed,flush=True)
        runner.run_experiment_from_config(cfg,device='cpu',seed_override=seed,results_dir=root/f'{name}_{seed}')
