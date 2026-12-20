"""Generate the paper's two data figures from private evaluation summaries."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as H
import json, sys
from collections import Counter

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
    with open(sys.argv[2]) as f:
        rows = [json.loads(row) for row in f]
    outcomes = Counter()
    for row in rows:
        m = row["metric"]
        n = m["search_calls"]
        key = "Correct" if m["em"] else "Wrong" if m["status"] == "answered" else "Stopped"
        outcomes[n, key] += 1
    pdf = Canvas("calls.pdf", pagesize=(240, 144))
    colors = [("Correct",teal), ("Wrong",navy), ("Stopped",rust)]
    for i,(key,color) in enumerate(colors):
        label(53+i*66,132,key,8.5,color)
    peak = max(Counter(r["metric"]["search_calls"] for r in rows).values())
    step = 85 / peak
    for tick in range(0,peak+1,3):
        y = 30 + step*tick
        line(20,y,237,y)
        label(10,y-2.5,str(tick),7.5,grey,False)
    low, high = min(outcomes)[0], max(outcomes)[0]
    width = 216 / (high-low+1)
    for n in range(low,high+1):
        x = 20 + (n-low+.5)*width
        y = 30
        for key,color in colors:
            count = outcomes[n,key]
            if count:
                pdf.setFillColor(H(color))
                pdf.rect(x-width*.34,y,width*.68,step*count,fill=1,stroke=0)
                y += step*count
        label(x,18,str(n),8,navy)
    label(129,4,"Search calls per question",8.2)
    pdf.save()
