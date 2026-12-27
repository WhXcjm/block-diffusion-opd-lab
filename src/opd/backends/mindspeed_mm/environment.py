"""Expose training backend packages only inside the separate MM process."""
from pathlib import Path


def training_environment(environment,project_root):
    result=dict(environment)
    paths=[str(Path(project_root)/'code'/name) for name in ['MindSpeed-MM','MindSpeed','Megatron-LM']]
    paths.extend(part for part in result.get('PYTHONPATH','').split(':') if part)
    result['PYTHONPATH']=':'.join(dict.fromkeys(paths))
    return result
