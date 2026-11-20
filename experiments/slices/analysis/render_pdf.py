"""Render a Korean report with embedded subsetted Noto fonts. No online assets or browser needed."""
import argparse
from pathlib import Path
from xml.sax.saxutils import escape
from lxml import html,etree
from fontTools.ttLib import TTFont
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.fontBuilder import FontBuilder
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont as PdfFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT,TA_CENTER
from reportlab.platypus import Paragraph,Table,TableStyle,Image

def font(src,dest,chars):
    f=TTFont(src,fontNumber=1); cm=f.getBestCmap()
    table={u:cm[u] for u in chars if u in cm}; glyphs=['.notdef']+sorted(set(table.values())-{'.notdef'}); gset=f.getGlyphSet();out={};metrics={}
    for g in glyphs:
        pen=TTGlyphPen(None); gset[g].draw(Cu2QuPen(pen,1.0,reverse_direction=True));out[g]=pen.glyph()
        metrics[g]=f['hmtx'].metrics[g]
    name=dest.stem;fb=FontBuilder(f['head'].unitsPerEm,isTTF=True);fb.setupGlyphOrder(glyphs);fb.setupCharacterMap(table);fb.setupGlyf(out);fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=1000,descent=-250);fb.setupNameTable({'familyName':name,'styleName':'Regular','fullName':name,'psName':name});fb.setupOS2(sTypoAscender=1000,sTypoDescender=-250,usWinAscent=1100,usWinDescent=280);fb.setupPost();fb.save(dest)

def render(infile,dest):
    tree=html.fromstring(infile.read_bytes().decode('utf-8'));wd=infile.parent
    chars=set(map(ord,tree.text_content()+'1234567890 / TwinResolve 충전 제어 성능 진단'))
    for nm,weight in [('TRk','Regular'),('TRkb','Bold')]:
        tmp=wd/(nm+'.ttf');font('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',tmp,chars);pdfmetrics.registerFont(PdfFont(nm,str(tmp)))
    def style(size,lead,c='#18343D',bold=False,align=TA_LEFT):
        return ParagraphStyle('p',fontName='TRkb' if bold else 'TRk',fontSize=size,leading=lead,textColor=colors.HexColor(c),alignment=align,spaceBefore=0,spaceAfter=0,allowWidows=1,allowOrphans=1,wordWrap=None,splitLongWords=True)
    c=canvas.Canvas(str(dest),pagesize=A4,pageCompression=1);c.setTitle('TwinResolve 충전 제어 성능 진단');c.setAuthor('TwinResolve 분석')
    w,h=A4;ml=41;T=w-2*ml;maxh=h-113; secs=tree.xpath('//section')
    def markup(e):return escape(e.text or '')+''.join(etree.tostring(el,method='html',encoding='unicode',with_tail=True) for el in e)
    def contents(section,scale):
        items=[]
        for a in section:
            if a.tag=='div':continue
            if a.tag=='figure':
                img=Image(str(wd/'arrival_congestion.png'));factor=min((T-12)/img.imageWidth,(345*scale)/img.imageHeight);img.drawWidth=img.imageWidth*factor;img.drawHeight=img.imageHeight*factor;items.append((img,7,5));continue
            if a.tag!='table':
                if a.tag=='h1':sz,lh,col,before,after,bd=22,31,'#123845',0,5,True
                elif a.tag=='h3':sz,lh,col,before,after,bd=12.5,19,'#11695F',11,3,True
                elif a.get('class')=='dek':sz,lh,col,before,after,bd=11.2,18,'#315063',0,7,False
                elif a.get('class')=='note':sz,lh,col,before,after,bd=8.35,13,'#4B6067',2,4,False
                else:sz,lh,col,before,after,bd=10.0,16.7,'#18343D',2,3,False
                items.append((Paragraph(markup(a),style(sz*scale,lh*scale,col,bd)),before*scale,after*scale))
                continue
            trs=a.xpath('.//tr');n=len(trs[0]);heads=[v.text_content() for v in trs[0]]
            if heads[0]=='도착 시 구분':sizes=[.23,.075,.10,.198,.198,.199]
            elif heads[0]=='그룹':sizes=[.16,.10,.10,.08,.25,.14,.17]
            elif heads[0]=='변경':sizes=[.44,.28,.28]
            elif n==7:sizes=[.17]+[.83/6]*6
            elif n==6:sizes=[.18]+[.82/5]*5
            elif n==5:sizes=[.27]+[.73/4]*4
            else:sizes=[1/n]*n
            align=(TA_LEFT,TA_CENTER)
            rows=[];dense=a.get('class')=='wide'
            for i,tr in enumerate(trs):
                fs=(7.65 if dense else 8.7)*scale
                rows.append([Paragraph(escape(td.text_content()),style(fs,fs*1.48,'#164941' if i==0 else '#203945',i==0,align[int(j>0)])) for j,td in enumerate(tr)])
            t=Table(rows,colWidths=[T*q for q in sizes],hAlign='LEFT');line=colors.HexColor('#CFDDDC');st=[('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DEEDE9')),('LINEABOVE',(0,0),(-1,0),.7,colors.HexColor('#59928B')),('LINEBELOW',(0,0),(-1,-1),.3,line),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),4*scale),('RIGHTPADDING',(0,0),(-1,-1),4*scale),('TOPPADDING',(0,0),(-1,-1),3.8*scale),('BOTTOMPADDING',(0,0),(-1,-1),3.8*scale)]
            for i in range(2,len(rows),2):st.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor('#F2F7F6')))
            t.setStyle(TableStyle(st));items.append((t,3*scale,4*scale))
        return items
    for i,section in enumerate(secs):
        f=1.
        for rep in range(16):
            items=contents(section,f)
            sizes=[it.wrapOn(c,T,maxh)[1]+pre+post for it,pre,post in items]
            if sum(sizes)<=maxh:break
            f*=.97
        if f<.82 or sum(sizes)>maxh:raise ValueError(('page layout',i+1,f,sum(sizes),maxh))
        c.setFillColor(colors.HexColor('#17736B'));c.setFont('TRkb',9);c.drawString(ml,h-39,'TwinResolve   /   충전 제어 성능 진단');c.setStrokeColor(colors.HexColor('#32867D'));c.setLineWidth(1);c.line(ml,h-47,w-ml,h-47)
        y=h-58
        for (it,pre,post),height in zip(items,sizes):
            y-=height-post; x=ml+(T-it.drawWidth)/2 if isinstance(it,Image) else ml;it.drawOn(c,x,y);y-=post
        c.setFont('TRk',8.4);c.setFillColor(colors.HexColor('#5B7077'));c.drawRightString(w-ml,24,f'{i+1} / {len(secs)}');c.showPage()
        print(i+1,round(f,3),round(y,1))
    c.save()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('html',type=Path);a.add_argument('pdf',type=Path);o=a.parse_args();render(o.html,o.pdf)
