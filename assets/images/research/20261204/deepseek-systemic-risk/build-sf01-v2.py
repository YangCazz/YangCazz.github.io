from pathlib import Path
from html import escape

DEST = Path(__file__).resolve().parent
NAVY='#0B2045'; BLUE='#1767B4'; TEAL='#087E83'; ORANGE='#F06A22'; GREY='#8091AA'
PALE_BLUE='#EDF4FC'; PALE_TEAL='#EDF8F7'; PALE_ORANGE='#FFF2E8'

class Plate:
    def __init__(self, title, desc):
        self.s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1536" height="1024" viewBox="0 0 1536 1024" role="img" aria-labelledby="title desc"><title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
                  f'<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="{NAVY}"/></marker></defs>',
                  '<rect width="1536" height="1024" fill="#FFFFFF"/>',
                  '<g font-family="Times New Roman, Liberation Serif, serif">']
        self.text(768,75,title,48,bold=True,align='middle')
    def text(self,x,y,s,size=26,ink=NAVY,bold=False,align='start'):
        self.s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{ink}" font-weight="{"700" if bold else "400"}" text-anchor="{align}">{escape(s)}</text>')
    def block(self,x,y,w,h,stroke=NAVY,fill='#FFFFFF',dash=False):
        dash=' stroke-dasharray="8 8"' if dash else ''
        self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2.5"{dash}/>')
    def line(self,*points,color=NAVY,width=2.5,arrow=False,dash=False):
        d='M'+' L'.join(f'{x},{y}' for x,y in points)
        tail=(' marker-end="url(#arrow)"' if arrow else '')+(' stroke-dasharray="8 8"' if dash else '')
        self.s.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{tail}/>')
    def badge(self,x,y,k):
        self.s.append(f'<circle cx="{x}" cy="{y}" r="24" fill="{NAVY}"/>')
        self.text(x,y+9,k,27,'#FFFFFF',True,'middle')
    def slabs(self,x,y,stroke,fill,cols=3):
        for i in reversed(range(cols)):
            self.block(x+13*i,y-9*i,56,50,stroke,fill)
        for i in range(3):
            self.line((x+12,y+14+i*10),(x+41,y+14+i*10),color=stroke,width=1.3)
    def document(self,x,y,stroke,fill):
        self.block(x,y,54,70,stroke,fill)
        for i in range(3):
            self.line((x+10,y+25+12*i),(x+42-i*5,y+25+12*i),color=stroke,width=1.4)
    def save(self,name):
        (DEST/name).write_text('\n'.join(self.s+['</g></svg>','']),encoding='utf-8')

p=Plate('One model, two release decisions','A single candidate is evaluated separately for a hosted service and for open weights. Hosted safeguards do not travel with the weights.')
p.text(768,118,'The safeguards available after release differ by channel.',26,align='middle')
p.line((45,149),(1491,149),color=GREY,width=1.4)
for y,num,title in [(208,'1','Hosted service'),(556,'2','Open weights')]:
    p.badge(68,y-10,num);p.text(109,y,title,37,bold=True)
p.line((45,504),(1491,504),color=GREY,width=1.4)
for y in [287,638]:
    p.block(65,y,233,115,TEAL,PALE_TEAL)
    p.slabs(86,y+45,TEAL,PALE_TEAL)
    p.text(186,y+51,'Candidate',24,bold=True);p.text(186,y+82,'model',24,bold=True)
    p.line((298,y+56),(389,y+56),arrow=True)
    p.line((842,y+56),(929,y+56),arrow=True)
    p.line((1122,y+56),(1213,y+56),arrow=True)
p.block(395,266,447,156,BLUE,PALE_BLUE)
p.text(425,314,'Assess the hosted system',31,bold=True)
p.text(425,355,'Model + service safeguards',24)
p.text(425,388,'+ operating controls',24)
p.block(935,287,187,115,ORANGE,PALE_ORANGE)
p.text(1029,334,'Service review',27,bold=True,align='middle')
p.text(1029,370,'If acceptable',23,align='middle')
p.block(1219,277,251,137,BLUE,PALE_BLUE)
p.text(1345,328,'Web / API',30,bold=True,align='middle')
p.text(1345,369,'Can limit or pause',22,align='middle')
p.text(396,464,'For a dual-channel candidate, this decision comes first.',23)
p.block(395,613,447,166,BLUE,PALE_BLUE)
p.text(425,663,'Assess downloadable weights',30,bold=True)
p.text(425,703,'Without hosted safeguards',24)
p.text(425,737,'All four risk areas',24)
p.block(935,638,187,115,ORANGE,PALE_ORANGE)
p.text(1029,684,'Weights review',26,bold=True,align='middle')
p.text(1029,720,'If acceptable',23,align='middle')
p.block(1219,621,251,146,BLUE,PALE_BLUE)
p.text(1345,660,'Local copies',30,bold=True,align='middle')
for i in range(3):p.document(1260+i*64,675,BLUE,'#FFFFFF')
p.line((397,811),(397,846),(442,846),color=GREY,width=1.6)
p.text(457,855,'L3: evidence of a sufficient margin before public weights release.',25)
p.line((45,915),(1491,915),color=GREY,width=1.4)
p.text(55,970,'Source: DeepSeek policy summary, sections II and VII. Schematic; no release outcome is implied.',23)
p.save('release-gates-v2.svg')

p=Plate('Cryptography news: three kinds of evidence','Public lattice research, government assessment of separate disclosures and an industry migration statement have distinct meanings. None establishes a practical RSA-2048 break.')
p.text(768,118,'Public record, 30 November–2 December 2026',26,align='middle')
p.line((45,149),(1491,149),color=GREY,width=1.4)
p.line((85,220),(85,746),color=GREY,width=1.4)
rows=[
 (195,'1','30 Nov / 1 Dec',BLUE,PALE_BLUE,'Published research and review','Anthropic: theoretical results on structured lattices.','CIRG and NCSC: no practical break of current standards.'),
 (408,'2','2 Dec',TEAL,PALE_TEAL,'Government assessment','ONCD, NSA and CISA discuss disclosures about some systems.','The public statement does not identify those algorithms.'),
 (621,'3','2 Dec',ORANGE,PALE_ORANGE,'Industry statement','Eight companies call for faster adoption of NIST standards.','The statement recommends migration.')]
for y,k,day,c,fill,title,l1,l2 in rows:
    p.badge(85,y+39,k);p.text(133,y+48,day,28,bold=True)
    p.document(337,y+26,c,fill)
    p.line((410,y+60),(488,y+60),arrow=True)
    p.block(497,y,970,150,c,fill)
    p.text(532,y+45,title,32,bold=True)
    p.text(532,y+90,l1,24)
    p.text(532,y+123,l2,23)
p.line((45,813),(1491,813),color=GREY,width=1.4)
p.text(60,873,'RSA-2048:',32,bold=True)
p.text(243,873,'These public sources do not establish a practical break.',31)
p.text(61,958,'Source: CIRG, UK NCSC, the U.S. agency statement and the eight-company statement.',23)
p.save('rsa-evidence-v2.svg')
