"""Install the ten requested skills using Codex's official installer."""
import json
import pathlib
import subprocess
import sys

SOURCES = [
    ('pbakaus/impeccable', '.agents/skills/impeccable'),
    ('Nutlope/hallmark', 'skills/hallmark'),
    ('addyosmani/agent-skills', 'skills/context-engineering'),
    ('DietrichGebert/ponytail', 'skills/ponytail'),
    ('morluto/rea', '.agents/skills/reverse-engineer-anything'),
    ('affaan-m/ECC', 'skills/agent-harness-construction'),
    ('mattpocock/skills', 'skills/engineering/code-review'),
    ('nextlevelbuilder/ui-ux-pro-max-skill', '.claude/skills/ui-ux-pro-max'),
    ('AgriciDaniel/claude-seo', 'skills/seo-agentic'),
    ('coreyhaines31/marketingskills', 'skills/analytics'),
]

if __name__ == '__main__':
    installer = pathlib.Path.home() / '.codex/skills/.system/skill-installer/scripts/install-skill-from-github.py'
    results = []
    for repo, path in SOURCES:
        result = subprocess.run([sys.executable, str(installer), '--repo', repo, '--path', path], capture_output=True, text=True)
        entry = dict(repo=repo, path=path, success=result.returncode == 0, output=(result.stdout + result.stderr).strip())
        results.append(entry)
        print(json.dumps(entry), flush=True)
    pathlib.Path('docs').mkdir(exist_ok=True)
    pathlib.Path('docs/skills-installation.json').write_text(json.dumps(results, indent=2))
