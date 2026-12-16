import re
from content import *
def splitrun(s):
    out=[]
    rx=re.compile(r'\[([^\]]+)\]\(([^)]+)\)|\*\*([^*]+)\*\*|`([^`]+)`')
    start=0
    for m in rx.finditer(s):
        if start<m.start():out.append(('plain',s[start:m.start()],None))
        label,url,bold,code=m.groups()
        if label:out.append(('link',label,url))
        elif bold:out.append(('bold',bold,None))
        else:out.append(('code',code,None))
        start=m.end()
    if start<len(s):out.append(('plain',s[start:],None))
    return out
def mdtext(in_repo=False):
    a=[]
    def emit(s):a.append(s)
    if in_repo:
        emit('## 2026-12-13 · '+title)
        emit('Assessment of `e9cf828` on `astra-interim`. See [the two-size comparison](BENCHLOG.md#two-sizes-for-one-connected-table) for round medians and workspace. The printable report, editable document and measurements are in `persistent/knechtli-review/` under the sibling `bismuth-coordinator` directory. The checker and full replay archives are in `persistent/flow/`.')
    else:
        emit('# '+title)
        emit('Internal engineering review  ·  13 December 2026  ·  Bismuth `e9cf828`')
    for idx,(heading,_,blocks) in enumerate(pages):
        if idx:emit(('### ' if in_repo else '## ')+heading)
        for k,*v in blocks:
            s=v[0] if v else ''
            if k=='h':emit(('#### ' if in_repo else '### ')+s)
            elif k=='table':
                hh,rr,ww,num,best=v
                row=lambda a:'| '+' | '.join(a)+' |'
                emit(row(hh)+'\n'+row(['---:' if i in num else '---' for i in range(len(hh))])+'\n'+'\n'.join(row(['**'+c+'**' if (i,j) in best else c for j,c in enumerate(vals)])for i,vals in enumerate(rr,1)))
            elif k=='lead':emit('**'+s+'**')
            elif k=='point':emit('- '+s)
            elif k=='scope':emit(' → '.join(scope[:2]+['**'+scope[2]+'**',scope[-1]])+'. '+limits)
            elif k=='chart':emit(charttext())
            elif k=='code':emit('```bash\n'+s+'\n```')
            elif k=='call':emit('> '+s)
            else:emit(s)
    result='\n\n'.join(a)+'\n'
    if in_repo:result=result.replace(blob,'')
    return result
if __name__=='__main__':
    (home/'Bismuth-review.md').write_text(mdtext())
    (home/'src'/'handoff.md').write_text(mdtext(True))
