"""Replicate the perturbation across both output axes after fixing all three screens."""
from pathlib import Path
src = Path('digitmany.py').read_text()
src = src.replace('for count in (1,16,32,64,96,128):','''count = 128
for p in (1,2,4,8,16,32):''')
src = src.replace("'many'+str(count)", "'square'+str(p)")
src = src.replace('f[:35,:count]','f[:2*p+33,:count]').replace('r[:count,0]', 'r[:count,:p]')
src = src.replace('blocks[7,0,:35] = [1]+[2.**-54]*32+[-1,2.**-10]', '''m = 2*p+33
                blocks[7,:p,:m] = [1]*p+[p*2.**-54]*32+[-1]*p+[p*2.**-10]''')
src = src.replace('blocks[7,:35,0] = blocks[7,0,:35]', 'blocks[7,:m,:p] = blocks[7,:p,:m].T.copy()')
src = src.replace('= 2.**-10 + 2.**-49','= p*(2.**-10 + 2.**-49)')
src = src.replace('goal = -count*','goal = -count*p*').replace('[name,count,goal','[name,count*p,goal')
exec(compile(src,'digitcross','exec'))
