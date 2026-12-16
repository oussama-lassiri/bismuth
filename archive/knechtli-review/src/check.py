from data import *
import pymupdf as fitz
from PIL import Image
folder=home/'checks'
doc=fitz.open(str(home/'Bismuth-review.pdf'))
assert len(doc)==7
thumbs=[]
for i,p in enumerate(doc,1):
    t=p.get_text()
    assert '\ufffd' not in t
    links=p.get_links()
    assert sum('page' in l for l in links)==7
    blocks=p.get_text("dict")['blocks']
    spans=[s for b in blocks if b['type']==0 for l in b['lines'] for s in l['spans']]
    out=[s['text'][:62] for s in spans if s['bbox'][0] < 46 or s['bbox'][2] >p.rect.width-46]
    if out: print('Page',i,'margin',out)
    p.get_pixmap(matrix=fitz.Matrix(1.16,1.16)).save(folder/f'p{i}.png')
    pix=p.get_pixmap(matrix=fitz.Matrix(.54,.54));thumbs.append(Image.frombytes("RGB",(pix.width,pix.height),pix.samples))
w,h=thumbs[0].size
for j in range(2):
    target=Image.new('RGB',(4*(w+6),h+9),'#cad5de')
    for i,img in enumerate(thumbs[4*j:4*(j+1)]):target.paste(img,(i*(w+6)+3,4))
    target.save(folder/f'overview{j}.png')
print('Bookmarks',len(doc.get_toc()),'links',sum(len(p.get_links()) for p in doc))
