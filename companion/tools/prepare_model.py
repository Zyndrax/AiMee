"""Prepare the already extracted Mk6 model, leaving the original manifest intact."""
import json
import pathlib

root=pathlib.Path('data/models/mk6')
model=json.loads((root/'Mk6.model3.json').read_text())
model['HitAreas']=[]
model['FileReferences']['Expressions']=[{'Name':p.name.removesuffix('.exp3.json'),'File':'Expressions/'+p.name} for p in (root/'Expressions').glob('*.exp3.json')]
model['FileReferences']['Motions']={'Idle':[{'File':'Motions/idle.motion3.json'}],'Sleep':[{'File':'Motions/Sleep.motion3.json'}]}
cdi=json.loads((root/'Mk6.cdi3.json').read_text())
ids=[p['Id'] for p in cdi.get('Parameters',[])]
print('Eye/mouth parameters:',[p for p in ids if any(w in p.lower() for w in ['eye','mouth'])])
model['Groups']=[{'Target':'Parameter','Name':'EyeBlink','Ids':[p for p in ids if p in ['ParamEyeLOpen','ParamEyeROpen']]},{'Target':'Parameter','Name':'LipSync','Ids':[p for p in ids if p=='ParamMouthOpenY']}]
(root/'AiMee.model3.json').write_text(json.dumps(model,indent=2))
print('Prepared model manifest with expressions and idle motion.')
