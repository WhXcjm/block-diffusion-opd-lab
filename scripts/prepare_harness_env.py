"""Install the pinned CPU harness in an isolated overlay of the existing MM Python."""
import importlib.metadata as metadata
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from opd.env import environment
from opd.evaluation.harness import HARNESS_COMMIT


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume-incomplete',action='store_true')
    parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    settings = environment()
    root = Path(settings['OPD_PROJECT_ROOT'])
    environment_dir = root / 'env/harness'
    repo=root/'code/lm-eval-harness'
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if commit != HARNESS_COMMIT: raise ValueError('Harness checkout changed')
    if environment_dir.exists() and (not args.resume_incomplete or not (environment_dir/'pyvenv.cfg').exists()
                                 or (environment_dir/'environment.json').exists()):
        raise FileExistsError('Only an explicitly selected incomplete harness environment can be continued')
    base={d.metadata['Name']:d.version for d in metadata.distributions()}
    if base.get('math-verify')!='0.9.0':raise ValueError('Expected the already verified Math-Verify baseline')
    if not environment_dir.exists():subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(environment_dir)],check=True)
    python=environment_dir/'bin/python';constraints=environment_dir/'base-constraints.txt'
    # pytablewriter/typepy requires dateutil <3. Keep this override confined to
    # the CPU scoring environment; the training/generation base stays intact.
    overrides={'python-dateutil':'2.9.0.post0','pip':'23.0.1'}  # pip comes from Python 3.10 ensurepip.
    constraints.write_text(''.join(f'{k}=={v}\n' for k,v in sorted(base.items()) if k not in overrides))
    os.environ['PIP_CACHE_DIR']=str(root/'env/packages/harness-pip')
    packages=['evaluate==0.4.6','sacrebleu==2.5.1','rouge-score==0.1.2','word2number==1.1',
              'more-itertools==10.8.0','sqlitedict==2.1.0','pytablewriter==1.2.1','python-dateutil==2.9.0.post0']
    if not args.verify_only:
        with tempfile.TemporaryDirectory(prefix='opd-harness-build-') as temporary:
            source=Path(temporary)/'source'
            shutil.copytree(repo,source,ignore=shutil.ignore_patterns('.git','__pycache__','build','*.egg-info'))
            subprocess.run([str(python),'-m','pip','install','--no-deps','--no-build-isolation',str(source)],check=True)
        subprocess.run([str(python),'-m','pip','install','--index-url',settings['OPD_PIP_INDEX_URL'],
            '--constraint',str(constraints),'--report',str(environment_dir/'install-report.json'),*packages],check=True)
    installed=json.loads(subprocess.check_output([str(python),'-c',
        "import importlib.metadata as m,json;print(json.dumps({d.metadata['Name']:m.version(d.metadata['Name']) for d in m.distributions()}))"],text=True))
    changed={k:(v,installed.get(k)) for k,v in base.items() if installed.get(k)!=overrides.get(k,v)}
    if changed:raise RuntimeError('Scoring dependencies replaced existing runtime packages: '+str(changed))
    receipt={'passed':True,'harness_commit':commit,'executable':str(python),'base_executable':sys.executable,
        'baseline_packages_preserved_except_isolated_overrides':True,'isolated_cpu_overrides':overrides,
        'packages':installed,'requested_packages':packages}
    (environment_dir/'environment.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'passed':True,'environment':str(environment_dir),'harness_commit':commit}),flush=True)


if __name__=='__main__':main()
