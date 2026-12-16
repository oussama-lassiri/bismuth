from text import *
from xml.sax.saxutils import escape,quoteattr
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
for nick,n in [('Body','DejaVuSans'),('Bold','DejaVuSans-Bold'),('Mono','DejaVuSansMono')]:
    fm.registerFont(TTFont(nick,'/usr/share/fonts/truetype/dejavu/'+n+'.ttf'))
fm.registerFontFamily('Body',normal='Body',bold='Bold',italic='Body',boldItalic='Bold')
W,H=A4
L=48;R=W-48;T=R-L
ink='#172F48';body='#22394B';dim='#415B6B';soft='#E8F4F2';teal='#00695F';navy='#225786';brown='#9D4128';light='#F1F5F8';border='#CFDBE1';white='#FFFFFF'
c=canvas.Canvas(str(home/'Bismuth-review.pdf'),pagesize=A4,pageCompression=1)
c.setTitle(title);c.setAuthor('Bismuth engineering');c.setSubject('Measured results and readiness for a Wuppertal research trial')
def color(v):return colors.HexColor(v)
def label(x,y,s,face='Body',pt=10,fill=ink,align='l'):
    c.setFillColor(color(fill));c.setFont(face,pt)
    dict(l=c.drawString,r=c.drawRightString,m=c.drawCentredString)[align](x,y,s)
def bar(x,y,w,h,fill):
    c.setFillColor(color(fill));c.rect(x,y,w,h,fill=1,stroke=0)
def line(x,y,w,col=border,h=.7):bar(x,y,w,h,col)
def markup(s):
    out=[]
    for k,t,u in splitrun(s):
        text=escape(t)
        if k=='link':text=f'<link href={quoteattr(u)} color="{navy}"><u>{text}</u></link>'
        if k=='bold':text=f'<font name="Bold">{text}</font>'
        if k=='code':text=f'<font name="Mono" color="{navy}">{text}</font>'
        out.append(text)
    return ''.join(out)
def para(s,w,pt,lh,ink=body,bold=False,right=False):
    st=ParagraphStyle('normal',fontName='Bold' if bold else 'Body',fontSize=pt,leading=lh,textColor=color(ink),alignment=2 if right else 0,allowWidows=0,allowOrphans=0,splitLongWords=0)
    p=Paragraph(markup(s),st)
    pw,ph=p.wrap(w,1000)
    return p,ph
def scopefig(y,render,pt):
    gap=13;sw=(T-3*gap)/4;bh=47
    if render:
        for i,k in enumerate([['Prepare field','samples'],['Compute quark','propagation'],['Form the','441 entries'],['Fit particle','energies']]):
            a=L+i*(sw+gap); hi=i==2
            bar(a,y-bh,sw,bh,teal if hi else light)
            for j,text in enumerate(k):label(a+sw/2,y-20-j*12.7,text,'Bold' if hi else 'Body',9.5,white if hi else ink,'m')
            if i<3:label(a+sw+gap/2,y-26,'→','Bold',10.3,dim,'m')
    y-=bh+6
    p,h=para(limits,T,pt*.87,pt*1.22,dim)
    if render:p.drawOn(c,L,y-h)
    return y-h-7
def compare(y,render):
    if render:
        label(L,y-11,'Repeated CPU time compared with Intel oneMKL','Bold',10,ink)
        mid=L+305;scale=4.5
        label(mid,y-26,'Same time','Body',8.5,dim,'m')
        label(L+123,y-26,'Less time','Bold',8.5,teal)
        label(R,y-26,'More time','Bold',8.5,brown,'r')
        for i,(tag,diff) in enumerate(plotted()):
            cy=y-42-i*21;end=mid+diff*scale;pos=diff>0
            label(L,cy-3,tag,'Bold',9.8,ink)
            bar(L+123,cy-5,T-123,10,light)
            bar(min(mid,end),cy-5,abs(diff*scale),10,brown if pos else teal)
            label(end+(6 if pos else -6),cy-3,f'{abs(diff):.1f}%','Bold',9.6,brown if pos else teal,'l' if pos else 'r')
        bar(mid-.45,y-72,.9,42,ink)
    q='Generated inputs only. Against OpenBLAS, Bismuth used 36.9% less time at 800 and 5.6% more at 1,300.'
    p,height=para(q,T,9.0,12,dim)
    if render: p.drawOn(c,L,y-77-height)
    return y-height-81
def tblock(y,render,pt,v):
    hh,rr,ww,num,best=v
    widths=[T*a/100 for a in ww];pad=7
    for i,cells in enumerate([hh]+rr):
        row=[]
        for j,cell in enumerate(cells):
            emph=(i,j) in best
            size=pt*(.85 if i==0 else .927)
            p,h=para(cell,widths[j]-2*pad,size,1.35*size,white if i==0 else teal if emph else body,not i or emph,j in num)
            row.append((p,h))
        full=max(h for p,h in row)+(11 if i else 10)
        if render:
            bar(L,y-full,T,full,ink if not i else light if i%2 else white)
            x=L
            for j,(p,ph) in enumerate(row):
                p.drawOn(c,x+pad,y-(full+ph)/2);x+=widths[j]
        y-=full
    if render:line(L,y,T)
    return y-6
def bodyblock(ix,pt,render):
    heading,tab,blocks=pages[ix]
    y=H-62
    ts=min(23.6, T/fm.stringWidth(heading,'Bold',1))
    if render:label(L,y-ts,heading,'Bold',ts,ink)
    y-=ts+13
    for k,*v in blocks:
        if k=='table':y=tblock(y-2,render,pt,v);continue
        if k=='scope':y=scopefig(y-2,render,pt);continue
        if k=='chart':y=compare(y-4,render);continue
        s=v[0]
        if k=='code':
            lines=s.splitlines()
            bh=12.8*len(lines)+15
            if render:
                bar(L,y-bh,T,bh,light)
                for i,t in enumerate(lines):label(L+10,y-16-i*12.8,t,'Mono',9.3,ink)
            y-=bh+7;continue
        style={'lead':(1.13,1.59,navy,False,0,9),'h':(1.18,1.55,ink,True,6,4),'p':(1,1.43,body,False,0,7),'point':(1,1.43,body,False,0,7),'note':(.87,1.22,dim,False,0,7),'call':(1.0,1.46,ink,False,4,0)}[k]
        sz,lh,fill,strong,top,bot=style
        y-=top
        x=14 if k=='call' else 13 if k=='point' else 0
        width=T-x-(12 if k=='call' else 0)
        p,ph=para(s,width,sz*pt,lh*pt,fill,strong)
        if k=='call':
            if render:
                bar(L,y-ph-21,T,ph+21,soft)
                bar(L,y-ph-21,3,ph+21,teal)
            y-=10
        if render:
            if k=='point':bar(L+1,y-pt,4,4,teal)
            p.drawOn(c,L+x,y-ph)
        y-=ph+bot
        if k=='call':y-=11
    return y
def header(ix):
    a=pages[ix]
    c.bookmarkPage('page'+str(ix)); c.addOutlineEntry(a[0],'page'+str(ix))
    label(L,H-37,'Bismuth','Bold',10.3,teal)
    label(L+59,H-37,'Engineering review','Body',9.7,dim)
    label(R,H-37,stamp,'Body',9.2,dim,'r')
    line(L,H-46,T)
    line(L,46,T)
    items=['Decision','Work','CPU','GPU','Risks','Trial','Replay']; x=L
    for i,word in enumerate(items):
        active=i==ix
        w=fm.stringWidth(word,'Bold',9)
        label(x,29,word,'Bold' if active else 'Body',9,teal if active else dim)
        if active:line(x,45,w,teal,2.1)
        c.linkRect('', 'page'+str(i),(x-2,25,x+w+3,42),relative=0,thickness=0)
        x+=w+18
    label(R,29,str(ix+1)+' / '+str(len(items)),'Bold',9,ink,'r')
for i,pageinfo in enumerate(pages):
    size=10.72
    while bodyblock(i,size,False)<59 and size>9.15:size=round(size-.04,2)
    header(i)
    bottom=bodyblock(i,size,True)
    print(i+1, pageinfo[1],size,round(bottom,2))
    if bottom<54:raise RuntimeError('Overflow')
    c.showPage()
c.save()
