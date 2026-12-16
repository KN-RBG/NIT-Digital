"""NwT – Photovoltaik: interaktives didaktisches Modell. Python 3, numpy, matplotlib."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons
from matplotlib.patches import Rectangle, Polygon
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
    fig=plt.figure(figsize=(15,9),facecolor='#f5f8fb'); fig.canvas.manager.set_window_title('NwT – Photovoltaik')
    fig.suptitle('Photovoltaik – Verschaltung, Teilverschattung und Bypassdioden',fontsize=17,y=.975)
    axc=fig.add_axes([.055,.50,.40,.365]); axi=fig.add_axes([.55,.55,.42,.32]); axp=fig.add_axes([.55,.13,.42,.32]);
    fig.text(.055,.925,'1  Schaltung',fontsize=12,weight='bold')
    fig.text(.055,.900,'Modul anklicken und unten die Bestrahlungsstärke einstellen.',fontsize=10)
    fig.text(.055,.465,'2  Einstellungen',fontsize=12,weight='bold')
    fig.text(.55,.925,'3  Kennlinien',fontsize=12,weight='bold')
    state={'g':np.ones((4,8,3)), 'selected':(0,3,0),'busy':False,'data':None,'nm':4,'ns':1}
    state['g'][0,3,:]=.5
    def slider(y,label,lo,hi,val,step): return Slider(fig.add_axes([.20,y,.23,.025]),label,lo,hi,valinit=val,valstep=step)
    counters=[]; count_text={}
    for y,key,label in [(.405,'nm','Module je String'),(.365,'ns','Parallele Strings')]:
        fig.text(.055,y+.012,label,va='center')
        minus=Button(fig.add_axes([.25,y,.032,.029],frameon=False),'−')
        count_text[key]=fig.text(.315,y+.015,str(state[key]),ha='center',va='center',weight='bold',fontsize=13)
        plus=Button(fig.add_axes([.35,y,.032,.029],frameon=False),'+')
        counters.append((key,minus,plus))
    sg=slider(.325,'Licht (%)',0,100,50,5)
    su=Slider(fig.add_axes([.65,.045,.28,.025]),'Arbeitspunkt (%)',0,100,valinit=65,valstep=.5)
    radio=RadioButtons(fig.add_axes([.055,.19,.16,.105]),['1 Diode / Modul','3 Dioden / Modul'],active=0)
    checks=CheckButtons(fig.add_axes([.23,.19,.24,.105]),['Bypassdioden','Vergleich ohne Bypass'],[True,True])
    for widget in (radio,checks):
        widget.ax.set_axis_off()
    names=['Einzelmodul','Reihe','Parallel','Schatten','Teilbereich']; buttons=[]
    for j,name in enumerate(names): buttons.append(Button(fig.add_axes([.055+j*.08,.105,.076,.035],frameon=False),name))
    fig.text(.055,.153,'Versuchsvorlagen',fontsize=11,weight='bold')
    reset=Button(fig.add_axes([.055,.045,.13,.035],frameon=False),'Alle unverschattet'); export=Button(fig.add_axes([.20,.045,.12,.035],frameon=False),'CSV exportieren')
    for btn in buttons+[reset,export]+[b for _,m,p in counters for b in (m,p)]:
        btn.color='#e2ebf3'; btn.hovercolor='#bfd6e8'; btn.ax.set_facecolor(btn.color); btn.label.set_fontsize(9)
        btn.ax.set_frame_on(True)
        for spine in btn.ax.spines.values(): spine.set_visible(False)
    info=fig.text(.055,.433,'',fontsize=9); status=fig.text(.055,.012,'',fontsize=9)
    def config(): return state['ns'],state['nm'],1 if radio.value_selected.startswith('1') else 3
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
        for key,txt in count_text.items(): txt.set_text(str(state[key]))
        axc.clear()
        axc.set_title('Lichtpfeile: PV-Modul | Grün: Bypass leitet | Orange: Auswahl',fontsize=9)
        axc.set_xlim(-.65,nm+.4); axc.set_ylim(-.72,ns-.20); axc.invert_yaxis(); axc.set_aspect('equal',adjustable='box'); axc.axis('off')
        wire='#34495e'
        for a in range(ns):
            ia=np.interp(up,u,c[a])
            axc.plot([-.35,.05],[a,a],color=wire,lw=1.3)
            axc.text(-.43,a,f'S{a+1}',ha='right',va='center',fontsize=8)
            for b in range(nm):
                for d in range(k):
                    x=b+.05+d*.90/k; w=.90/k; mid=x+w/2; q=g[a,b,d]
                    selected=(a,b,d)==state['selected']; h=min(1.,w/.55)
                    edge='#e68a00' if selected else '#243d54'
                    axc.add_patch(Rectangle((x+.05*w,a-.19*h),.90*w,.38*h,facecolor=plt.cm.Blues(.12+.38*q),edgecolor=edge,lw=2 if selected else .7,zorder=1))
                    # Schematic photovoltaic source: unequal plates with incoming light arrows.
                    axc.plot([x,mid-.08*w],[a,a],color=wire,lw=1.4,zorder=2)
                    axc.plot([mid+.08*w,x+w],[a,a],color=wire,lw=1.4,zorder=2)
                    axc.plot([mid-.08*w]*2,[a-.065*h,a+.065*h],color=wire,lw=2,zorder=3)
                    axc.plot([mid+.08*w]*2,[a-.12*h,a+.12*h],color=wire,lw=2,zorder=3)
                    for dx in [-.28,-.04]:
                        axc.annotate('',xy=(mid+(dx+.15)*w,a-.025*h),xytext=(mid+dx*w,a-.145*h),arrowprops=dict(arrowstyle='->',color='#8a6500',lw=.8),zorder=4)
                    axc.text(mid,a+.145*h,f'{q*100:.0f} %',ha='center',va='center',fontsize=6 if k==3 or nm>5 else 8,zorder=4)
                    if bp:
                        active=substring(np.array([ia]),q,k,False)[0]<-VD
                        col='#15966b' if active else wire
                        yy=a+.30; half=min(.055,.18*w); l=mid-half; r=mid+half
                        axc.plot([x,x,l],[a,yy,yy],color=col,lw=1.7)
                        axc.plot([r,x+w,x+w],[yy,yy,a],color=col,lw=1.7)
                        axc.add_patch(Polygon([(l,yy-half),(l,yy+half),(r,yy)],closed=True,facecolor=col,edgecolor=col))
                        axc.plot([r,r],[yy-half*1.25,yy+half*1.25],color=col,lw=1.7)
                        for xx in (x,x+w): axc.plot(xx,a,'o',color=wire,ms=2)
                axc.plot([b+.95,b+1.05 if b<nm-1 else nm+.05],[a,a],color=wire,lw=1.3)
                if a==0: axc.text(b+.5,a-.30,f'M{b+1}',ha='center',fontsize=8)
        axc.plot([-.35,-.35],[0,ns-1],color=wire); axc.plot([nm+.05,nm+.05],[0,ns-1],color=wire)
        axc.plot([-.35,-.35],[-.23,0],color=wire); axc.plot([nm+.05,nm+.05],[-.23,0],color=wire)
        axc.plot([-.35,nm+.05],[-.23,-.23],'o',mfc='white',mec=wire,ms=5)
        axc.text(-.35,-.35,'−',ha='center',weight='bold'); axc.text(nm+.05,-.35,'+',ha='center',weight='bold')
        info.set_text(f'Auswahl: String {s+1}, Modul {m+1}, Teilbereich {t+1}  |  G = {state["g"][s,m,t]*1000:.0f} W/m²')
        for ax,y,label in [(axi,total,'$I$ in A'),(axp,p,'$P$ in W')]:
            ax.clear(); ax.plot(u,y,color='#1269a0',lw=2.3,label='Aktuelle Verschaltung'); ax.set(xlabel='$U$ in V',ylabel=label,xlim=(0,nm*VOC*1.035)); ax.grid(alpha=.25); ax.set_ylim(bottom=0); ax.axvline(up,color='.45',ls=':'); ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',','))); ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
        if compare and bp:
            cc=calculate(g,k,False,sd,u).sum(axis=0); mask=cc>=0
            axi.plot(u[mask],cc[mask],'--',color='#c16b25',label='Ohne Bypass'); axp.plot(u[mask],u[mask]*cc[mask],'--',color='#c16b25',label='Ohne Bypass')
        for h in peaks(p):
            if h!=j: axp.plot(u[h],p[h],'o',mfc='white',mec='#1269a0'); axp.annotate('lokales Maximum',(u[h],p[h]),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8)
        axp.plot(u[j],p[j],'o',color='#25936a',label='Globaler MPP'); axi.plot(up,ip,'ko',ms=5,label='Arbeitspunkt'); axp.plot(up,pp,'ko',ms=5,label='Arbeitspunkt')
        axi.legend(loc='upper right',fontsize=8); axp.legend(loc='upper right',fontsize=8)
        fmt=lambda x:f'{x:.1f}'.replace('.',',')
        axi.set_title(f'Strom-Spannungs-Kennlinie (I-U) | {fmt(up)} V, {fmt(ip)} A',fontsize=10)
        axp.set_title(f'Leistungskennlinie (P-U) | MPP: {fmt(p[j])} W bei {fmt(u[j])} V',fontsize=10)
        su.valtext.set_text(f'{fmt(up)} V')
        state['data']=(u,total,p,c); fig.canvas.draw_idle()
    def shade(v):
        if state['busy']: return
        s,m,t=state['selected']; k=config()[2]; state['g'][s,m,:] = v/100 if k==1 else state['g'][s,m,:]; state['g'][s,m,t]=v/100; draw()
    def click(e):
        if e.inaxes!=axc or e.xdata is None: return
        ns,nm,k=config(); x,y=e.xdata,e.ydata; a=int(round(y)); b=int(np.floor(x)); d=int(np.floor((x-b-.05)/.90*k));
        if 0<=a<ns and 0<=b<nm and 0<=d<k and abs(y-a)<.24: state['selected']=(a,b,d); sync(); draw()
    def changed(_):
        if not state["busy"]: sync(); draw()
    def count(key,delta):
        state[key]=max(1,min(8 if key=='nm' else 4,state[key]+delta)); sync(); draw()
    def preset(idx):
        state['busy']=True; state['g'][:]=1; nm,ns,k=[(1,1,1),(4,1,1),(1,3,1),(4,1,1),(4,1,3)][idx]; state['nm']=nm; state['ns']=ns; radio.set_active(0 if k==1 else 1); state['selected']=(0,nm-1,0)
        if idx==3: state['g'][0,nm-1,:]=.5
        if idx==4: state['g'][0,nm-1,0]=.2
        state['busy']=False; sync(); draw()
    def clear(_): state['g'][:]=1; sync(); draw()
    def save(_):
        u,i,p,c=state['data']; path=Path.cwd()/'pv_messwerte.csv'
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f,delimiter=';'); w.writerow(['U (V)','I (A)','P (W)']+[f'I String {a+1} (A)' for a in range(len(c))]); w.writerows([[f'{v:.5f}'.replace('.',',') for v in row] for row in np.column_stack([u,i,p,c.T])])
        status.set_text(f'Gespeichert: {path}'); fig.canvas.draw_idle()
    for key,minus,plus in counters:
        minus.on_clicked(lambda _,key=key:count(key,-1)); plus.on_clicked(lambda _,key=key:count(key,1))
    radio.on_clicked(changed); sg.on_changed(shade); su.on_changed(draw); checks.on_clicked(draw); fig.canvas.mpl_connect('button_press_event',click)
    for j,b in enumerate(buttons): b.on_clicked(lambda _,j=j:preset(j))
    reset.on_clicked(clear); export.on_clicked(save); draw(); plt.show()
if __name__=='__main__': main()
