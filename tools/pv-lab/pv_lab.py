"""NwT – Photovoltaik: interaktives didaktisches Modell. Python 3, numpy, matplotlib."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import csv
from pathlib import Path

VOC, ISC, A, RS, RP, VD = 40., 10., 1.65, .25, 400., .5
# Ein-Dioden-Modell: U = w - I Rs, I = Iph - I0 expm1(w/a) - w/Rp.
I0 = (ISC - VOC/RP)/(np.expm1(VOC/A)-np.expm1(ISC*RS/A))
IPH = ISC + I0*np.expm1(ISC*RS/A)+ISC*RS/RP
N=2400

def substring(i,g,k,bypass):
    # monotone inverse of the diode equation; reverse breakdown deliberately omitted
    lo=np.full_like(i,-RP*(ISC*2+1)); hi=np.full_like(i,VOC+5)
    for _ in range(38):
        w=(lo+hi)/2
        f=g*IPH-I0*np.expm1(w/A)-w/RP-i
        lo=np.where(f>0,w,lo); hi=np.where(f>0,hi,w)
    v=((lo+hi)/2-i*RS)/k
    return np.maximum(v,-VD) if bypass else v

def calculate(gs,k,bypass,diode,u):
    """gs: strings x modules x substrings; return signed currents at common voltage."""
    currents=[]
    i=np.unique(np.r_[np.linspace(-ISC,ISC*1.15,N), np.linspace(0,ISC*1.05,N),np.asarray(gs).ravel()*ISC])
    cache={}
    for string in gs:
        v=np.zeros_like(i)
        for module in string:
            for g in module:
                key=(float(g),k,bypass)
                if key not in cache: cache[key]=substring(i,*key)
                v+=cache[key]
        if diode: v-=VD
        c=np.interp(u,v[::-1],i[::-1]); currents.append(np.maximum(c,0) if diode else c)
    return np.array(currents)

def peaks(p):
    return np.flatnonzero((p[1:-1]>p[:-2]) & (p[1:-1]>=p[2:]) & (p[1:-1]>0))+1

def main():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(15,9)); fig.canvas.manager.set_window_title('NwT – Photovoltaik')
    fig.suptitle('Photovoltaik – Verschaltung, Teilverschattung und Bypassdioden',fontsize=17)
    axc=fig.add_axes([.055,.50,.39,.36]); axi=fig.add_axes([.55,.55,.42,.32]); axp=fig.add_axes([.55,.13,.42,.32]);
    fig.text(.055,.91,'1  Versuch auswählen oder Module verschalten',fontsize=12,weight='bold')
    fig.text(.055,.885,'Module anklicken, danach Bestrahlungsstärke verändern.',fontsize=10)
    fig.text(.055,.47,'2  Einstellungen verändern',fontsize=12,weight='bold')
    fig.text(.55,.91,'3  Kennlinien untersuchen',fontsize=12,weight='bold')
    state={'g':np.ones((4,8,3)), 'selected':(0,3,0),'busy':False,'data':None}
    state['g'][0,3,:]=.5
    def slider(y,label,lo,hi,val,step): return Slider(fig.add_axes([.20,y,.23,.025]),label,lo,hi,valinit=val,valstep=step)
    sm=slider(.405,'Module in Reihe',1,8,4,1); ss=slider(.365,'Parallele Strings',1,4,1,1); sg=slider(.325,'Licht (%)',0,100,50,5); su=Slider(fig.add_axes([.63,.045,.30,.025]),'Arbeitspunkt (%)',0,100,valinit=65,valstep=.5)
    radio=RadioButtons(fig.add_axes([.055,.19,.16,.105]),['1 Diode / Modul','3 Dioden / Modul'],active=0)
    checks=CheckButtons(fig.add_axes([.23,.19,.24,.105]),['Bypassdioden','Vergleich ohne Bypass'],[True,True])
    names=['Einzelmodul','Reihe','Parallel','Schatten','Teilbereich']; buttons=[]
    for j,name in enumerate(names): buttons.append(Button(fig.add_axes([.045+j*.088,.105,.085,.037]),name))
    fig.text(.055,.153,'4  Versuchsvorlagen',fontsize=11,weight='bold')
    reset=Button(fig.add_axes([.055,.045,.13,.035]),'Alle unverschattet'); export=Button(fig.add_axes([.20,.045,.12,.035]),'CSV exportieren')
    info=fig.text(.055,.435,'',fontsize=9); status=fig.text(.055,.012,'',fontsize=9)
    def config(): return int(ss.val),int(sm.val),1 if radio.value_selected.startswith('1') else 3
    def sync():
        s,m,t=state['selected']; ns,nm,k=config(); state['selected']=(min(s,ns-1),min(m,nm-1),min(t,k-1)); s,m,t=state['selected']; state['busy']=True; sg.set_val(100*state['g'][s,m,t]); state['busy']=False
    def draw(_=None):
        if state['busy']: return
        ns,nm,k=config(); s,m,t=state['selected']; g=state['g'][:ns,:nm,:k].copy(); bp,compare=checks.get_status(); sd=False
        u=np.linspace(0,nm*VOC*1.035,2400); c=calculate(g,k,bp,sd,u); total=c.sum(axis=0); p=u*total
        # show generating quadrant; signed branch currents retained in sum
        valid=total>=-1e-8
        if not np.any(valid): valid[0]=True
        u=u[valid]; c=c[:,valid]; total=np.maximum(total[valid],0); p=u*total
        j=int(np.argmax(p)); up=min(u[-1],su.val/100*nm*VOC); ip=np.interp(up,u,total); pp=up*ip
        axc.clear(); axc.set_title('Dunkel = viel Licht  |  Hell = Schatten  |  Grün = Bypass leitet',fontsize=9); axc.set_xlim(-.65,nm+.4); axc.set_ylim(-.65,ns-.15); axc.invert_yaxis(); axc.axis('off')
        for a in range(ns):
            axc.plot([-.35,nm-.05],[a,a],color='.25',lw=1.3,zorder=0)
            axc.text(-.42,a,f'S{a+1}',ha='right',va='center',fontsize=8)
            for b in range(nm):
                for d in range(k):
                    x=b+.05+d*.78/k; q=g[a,b,d]; selected=(a,b,d)==state['selected'];
                    axc.add_patch(Rectangle((x,a-.23),.78/k-.015,.46,facecolor=plt.cm.Blues(.23+.65*q),edgecolor='#e68a00' if selected else '#243d54',lw=2.6 if selected else .7))
                    axc.text(x+.38/k,a,f'{q*100:.0f}',ha='center',va='center',fontsize=7 if nm>5 or k==3 else 10,color='white' if q>.65 else 'black')
                    if bp: axc.plot([x+.03,x+.78/k-.04],[a+.30,a+.30],color='#25936a' if substring(np.array([np.interp(up,u,c[a])]),q,k,False)[0]<-VD else '.65',lw=2)
                if a==0: axc.text(b+.44,a-.34,f'M{b+1}',ha='center',fontsize=8)
            if sd: axc.text(nm-.02,a,'▷|',va='center',fontsize=10)
        axc.plot([-.35,-.35],[0,ns-1],color='.25'); axc.plot([nm-.05,nm-.05],[0,ns-1],color='.25')
        info.set_text(f'Auswahl: String {s+1}, Modul {m+1}, Teilbereich {t+1}  |  G = {state["g"][s,m,t]*1000:.0f} W/m²')
        for ax,y,label in [(axi,total,'$I$ in A'),(axp,p,'$P$ in W')]:
            ax.clear(); ax.plot(u,y,color='#1269a0',lw=2.3,label='Gesamt'); ax.set(xlabel='$U$ in V',ylabel=label,xlim=(0,nm*VOC*1.035)); ax.grid(alpha=.25); ax.set_ylim(bottom=0); ax.axvline(up,color='.45',ls=':'); ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',','))); ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
        if ns>1:
            for a in range(ns): axi.plot(u,c[a],ls=':',label=f'String {a+1}',alpha=.7)
        if compare and bp:
            cc=calculate(g,k,False,sd,u).sum(axis=0); mask=cc>=0
            axi.plot(u[mask],cc[mask],'--',color='#c16b25',label='Ohne Bypass'); axp.plot(u[mask],u[mask]*cc[mask],'--',color='#c16b25',label='Ohne Bypass')
        for h in peaks(p):
            if h!=j: axp.plot(u[h],p[h],'o',mfc='white',mec='#1269a0'); axp.annotate('lokales Maximum',(u[h],p[h]),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8)
        axp.plot(u[j],p[j],'o',color='#25936a',label='Globaler MPP'); axi.plot(up,ip,'ko',ms=4); axp.plot(up,pp,'ko',ms=4)
        axi.legend(loc='upper right',fontsize=8); axp.legend(loc='upper right',fontsize=8)
        fmt=lambda x:f'{x:.1f}'.replace('.',',')
        axp.set_title(f'MPP: {fmt(u[j])} V | {fmt(total[j])} A | {fmt(p[j])} W    ·    Arbeitspunkt: {fmt(pp)} W',fontsize=10)
        state['data']=(u,total,p,c); fig.canvas.draw_idle()
    def shade(v):
        if state['busy']: return
        s,m,t=state['selected']; k=config()[2]; state['g'][s,m,:] = v/100 if k==1 else state['g'][s,m,:]; state['g'][s,m,t]=v/100; draw()
    def click(e):
        if e.inaxes!=axc or e.xdata is None: return
        ns,nm,k=config(); x,y=e.xdata,e.ydata; a=int(round(y)); b=int(np.floor(x)); d=int(np.floor((x-b-.05)/.78*k));
        if 0<=a<ns and 0<=b<nm and 0<=d<k and abs(y-a)<.24: state['selected']=(a,b,d); sync(); draw()
    def changed(_):
        if not state["busy"]: sync(); draw()
    def preset(idx):
        state['busy']=True; state['g'][:]=1; nm,ns,k=[(1,1,1),(4,1,1),(1,3,1),(4,1,1),(4,1,3)][idx]; sm.set_val(nm); ss.set_val(ns); radio.set_active(0 if k==1 else 1); state['selected']=(0,nm-1,0)
        if idx==3: state['g'][0,nm-1,:]=.5
        if idx==4: state['g'][0,nm-1,0]=.2
        state['busy']=False; sync(); draw()
    def clear(_): state['g'][:]=1; sync(); draw()
    def save(_):
        u,i,p,c=state['data']; path=Path.cwd()/'pv_messwerte.csv'
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f,delimiter=';'); w.writerow(['U (V)','I (A)','P (W)']+[f'I String {a+1} (A)' for a in range(len(c))]); w.writerows([[f'{v:.5f}'.replace('.',',') for v in row] for row in np.column_stack([u,i,p,c.T])])
        status.set_text(f'Gespeichert: {path}'); fig.canvas.draw_idle()
    sm.on_changed(changed); ss.on_changed(changed); radio.on_clicked(changed); sg.on_changed(shade); su.on_changed(draw); checks.on_clicked(draw); fig.canvas.mpl_connect('button_press_event',click)
    for j,b in enumerate(buttons): b.on_clicked(lambda _,j=j:preset(j))
    reset.on_clicked(clear); export.on_clicked(save); draw(); plt.show()
if __name__=='__main__': main()
