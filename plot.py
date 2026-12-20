"""Generate the paper's two data figures from private evaluation summaries."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as H
import json, sys
from reward import replay

navy,teal,rust,grey='#193552','#007466','#b94b24','#566679'
def label(x,y,t,size=9,c=navy,b=True):
    pdf.setFont('Helvetica-Bold' if b else 'Helvetica',size)
    pdf.setFillColor(H(c))
    pdf.drawCentredString(x,y,t)
def line(x,y,X,Y,c='#d6dfe6',w=.55):
    pdf.setStrokeColor(H(c)); pdf.setLineWidth(w); pdf.line(x,y,X,Y)
def dot(x,y,c):
    pdf.setFillColor(H(c));pdf.circle(x,y,3,stroke=0,fill=1)
def read(path):
    with open(path) as f:
        return json.load(f)

if __name__=='__main__':
    models=read(sys.argv[1])['models']
    pdf=Canvas('outcomes.pdf',pagesize=(480,146))
    for j,(field,name,unit,cap) in enumerate([
        ('em','Exact match','%',.5),('completion_rate','Completion','%',1),
        ('citation_valid_rate','Valid citations','%',1),('mean_search_calls','Search calls','',6)]):
        x=120*j
        label(x+59,132,name,10)
        for i,(model,key,color) in enumerate([('base','Init',grey),('sft','SFT',navy),('rl','RL',teal)]):
            v=models[model][field]
            h=79*v/cap
            u=x+23+36*i
            pdf.setFillColor(H(color));pdf.rect(u-11,22,22,h,fill=1,stroke=0)
            label(u,27+h,f'{v*100:.1f}%' if unit else f'{v:.2f}',8.3,color)
            label(u,8,key,8,color)
        line(x+5,22,x+113,22)
        if j:line(x,6,x,140)
    pdf.save()
    pdf=Canvas('replay.pdf',pagesize=(240,142))
    group=replay(read(sys.argv[2]))
    label(118,130,'Group B   /   Standardized advantage',9.8)
    for x in (-1,-.5,0,.5,1):
        u=125+x*79
        line(u,20,u,110,grey if x==0 else '#d6dfe6')
        label(u,9,str(x),8,grey,False)
    for i,row in enumerate(group):
        y=104-i*11
        label(16,y-2.6,str(i+1),7.5,grey)
        a=125+79*row['trained_advantage'];b=125+79*row['proposal_advantage']
        line(a,y,b,y,grey,1.5);dot(a,y,navy);dot(b,y,rust)
    label(69,116,'Training rule',8.5,navy);label(168,116,'Four-term replay',8.5,rust)
    pdf.save()
