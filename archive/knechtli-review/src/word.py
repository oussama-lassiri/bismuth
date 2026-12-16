from text import *
from docx import Document
from docx.shared import Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.enum.text import WD_TAB_ALIGNMENT,WD_ALIGN_PARAGRAPH as A
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as VA
from docx.text.run import Run
from zipfile import ZipFile
from lxml import etree
navy='172F48';body='22394B';dim='415B6B';soft='E8F4F2';teal='00695F';blue='225786';brown='9D4128';light='F1F5F8';white='FFFFFF'
def el(tag,**kw):
    z=OxmlElement('w:'+tag)
    for k,v in kw.items():z.set(qn('w:'+k),str(v))
    return z
d=Document()
info=d.core_properties
info.author='Bismuth engineering';info.title=title;info.subject='Measured results and readiness for a Wuppertal research trial';info.comments=''
section=d.sections[0]
section.page_height=Pt(842);section.page_width=Pt(595)
section.top_margin=Pt(58);section.bottom_margin=Pt(54)
section.left_margin=Pt(47);section.right_margin=Pt(47)
section.header_distance=Pt(27);section.footer_distance=Pt(24)
for st,sz,col,bold,before,after in [('Normal',11,body,False,0,6),('Heading 1',23,navy,True,0,10),('Heading 2',14,navy,True,6,3)]:
    s=d.styles[st];s.font.name='Arial';s.font.size=Pt(sz);s.font.bold=bold;s.font.color.rgb=RGBColor.from_string(col)
    fmt=s.paragraph_format;fmt.line_spacing=Pt(15 if st=='Normal' else 28 if st=='Heading 1' else 17)
    fmt.space_before=Pt(before);fmt.space_after=Pt(after)
def typ(r,pt=11,col=body,bold=False,font='Arial'):
    r.font.name=font;r.font.color.rgb=RGBColor.from_string(col);r.bold=bold;r.font.size=Pt(pt)
    return r
def text(p,s,pt=11,col=body,bold=False,lh=15,after=6):
    pf=p.paragraph_format;pf.line_spacing=Pt(lh);pf.space_after=Pt(after)
    for k,raw,link in splitrun(s):
        if k=='link':
            obj=OxmlElement('w:hyperlink');obj.set(qn('r:id'),p.part.relate_to(link,RT.HYPERLINK,is_external=True))
            node=OxmlElement('w:r');obj.append(node);p._p.append(obj)
            r=Run(node,p);r.text=raw;typ(r,pt,blue,bold);r.underline=True
        else:typ(p.add_run(raw),pt if k!='code' else pt-.8,col if k!='code' else blue,bold or k=='bold','Arial' if k!='code' else 'Consolas')
def sides(p):
    p.paragraph_format.tab_stops.add_tab_stop(Pt(501),WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.space_after=Pt(0)
    p.paragraph_format.line_spacing=Pt(13)
h=section.header.paragraphs[0];sides(h)
typ(h.add_run('Bismuth   '),10,teal,True);typ(h.add_run('Engineering review\t'+stamp),9.5,dim)
f=section.footer.paragraphs[0];sides(f)
typ(f.add_run('Bismuth    /    Wuppertal research assessment\t'),9,dim)
for name in ['PAGE','NUMPAGES']:
    if name=='NUMPAGES':typ(f.add_run(' / '),9,dim)
    f._p.append(el('fldSimple',instr=name))
def tab(hh,rows,weights,num=(),best=(),call=False):
    lines=([hh]+rows) if hh else rows
    t=d.add_table(rows=len(lines),cols=len(weights))
    t.autofit=False
    mar=el('tblCellMar')
    for edge,val in [('top',75),('bottom',75),('left',110),('right',110)]:mar.append(el(edge,w=val,type='dxa'))
    t._tbl.tblPr.append(mar)
    for j,w in enumerate(weights):t.columns[j].width=Pt(500*w/100)
    for i,vals in enumerate(lines):
        trp=t.rows[i]._tr.get_or_add_trPr();trp.append(el('cantSplit'))
        header=bool(hh) and i==0
        if header:trp.append(el('tblHeader'))
        for j,s in enumerate(vals):
            c=t.cell(i,j);c.width=Pt(500*weights[j]/100);c.vertical_alignment=VA.CENTER
            bg=soft if call else navy if header else light if i%2 else 'FBFCFD'
            c._tc.get_or_add_tcPr().append(el('shd',fill=bg))
            q=c.paragraphs[0]
            if j in num:q.alignment=A.RIGHT
            isbest=(i,j) in best
            text(q,s,11 if call else 10,navy if call else white if header else teal if isbest else body,header or isbest,15 if call else 13,0)
    return t
def leadpara(txt):text(d.add_paragraph(),txt,12.5,blue,False,17,7)
def notepara(txt):text(d.add_paragraph(),txt,9.5,dim,False,12.5,7)
for i,(heading,_,blocks) in enumerate(pages):
    p=d.add_heading(heading,1)
    if i:p.paragraph_format.page_break_before=True
    for k,*v in blocks:
        s=v[0] if v else ''
        if k=='h':d.add_heading(s,2)
        elif k=='table':tab(*v)
        elif k=='lead':leadpara(s)
        elif k=='note':notepara(s)
        elif k=='call':tab(None,[[s]],[100],call=True)
        elif k=='point':
            p=d.add_paragraph()
            p.paragraph_format.left_indent=Pt(12);p.paragraph_format.first_line_indent=Pt(-12)
            text(p,'•   '+s)
        elif k=='scope':
            tab(None,[scope],[23,28,26,23],best=((0,2),))
            notepara(limits)
        elif k=='chart':tab(None,[[charttext()]],[100],call=True)
        elif k=='code':
            p=d.add_paragraph();p._p.get_or_add_pPr().append(el('shd',fill=light))
            p.paragraph_format.line_spacing=Pt(14)
            typ(p.add_run(s),10,navy,False,'Consolas')
        else:text(d.add_paragraph(),s)
doc=home/'Bismuth-review.docx';d.save(doc)
with ZipFile(doc) as zf:
    assert zf.testzip() is None
    root=etree.fromstring(zf.read('word/document.xml'))
    ns={'w':qn('w:t')[1:].split('}')[0]}
    assert len(root.xpath('//w:pageBreakBefore',namespaces=ns))==6
    print('Word',len(Document(doc).tables),'tables,',len(root.xpath('//w:hyperlink',namespaces=ns)),'source links')
