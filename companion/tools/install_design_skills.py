"""Install exactly the requested repositories/selections; preserve existing skills."""
import json
import pathlib
import subprocess
import sys

if __name__ == '__main__':
    installer=pathlib.Path.home()/'.codex/skills/.system/skill-installer/scripts/install-skill-from-github.py'
    destination=pathlib.Path.home()/'.codex/skills'
    sources=json.loads(pathlib.Path('docs/additional-skill-sources.json').read_text())
    results=[]
    for source in sources:
        repo=source['repo']
        if repo=='Zyndrax/tasklane':continue
        paths=source['skills']
        if repo=='vercel-labs/agent-skills':paths=[p for p in paths if p.split('/')[-2] in ['web-design-guidelines','writing-guidelines']]
        if repo=='anthropics/skills':paths=[p for p in paths if p.split('/')[-2]=='frontend-design']
        for path in paths:
            folder=str(pathlib.PurePosixPath(path).parent)
            name=pathlib.PurePosixPath(folder).name
            # Two requested packs have a prototype skill. Keep both without overwriting.
            if name=='prototype':name=('emil-' if repo.startswith('emilkowalski/') else 'design-for-ai-')+name
            if (destination/name).exists():
                entry={'repo':repo,'path':folder,'name':name,'status':'already installed'}
            else:
                result=subprocess.run([sys.executable,str(installer),'--repo',repo,'--ref',source['sha'],'--path',folder,'--name',name],capture_output=True,text=True)
                entry={'repo':repo,'path':folder,'name':name,'status':'installed' if result.returncode==0 else 'failed','output':(result.stdout+result.stderr).strip()}
            results.append(entry);print(json.dumps(entry),flush=True)
    for name in ['impeccable','hallmark','ui-ux-pro-max']:
        results.append({'name':name,'status':'already installed' if (destination/name/'SKILL.md').exists() else 'missing'})
    pathlib.Path('docs/design-skills-installation.json').write_text(json.dumps(results,indent=2))
