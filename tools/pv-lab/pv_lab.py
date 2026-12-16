"""NwT – Photovoltaik: interaktives didaktisches Modell. Python 3, numpy, matplotlib."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons
from matplotlib.patches import Rectangle, Polygon
from matplotlib.ticker import FuncFormatter
import csv
import re
from pathlib import Path

VOC, ISC, A, RS, RP, VD = 40., 10., 1.65, .25, 400., .5
# Ein-Dioden-Modell: U = w - I Rs, I = Iph - I0 expm1(w/a) - w/Rp.
I0 = (ISC - VOC/RP)/(np.expm1(VOC/A)-np.expm1(ISC*RS/A))
IPH = ISC + I0*np.expm1(ISC*RS/A)+ISC*RS/RP
N=2400
MEASURED=None
# Illustrative module classes, not manufacturer specifications.
MODULE_TYPES=[
    ('Kleinmodul',22.,5.5),
    ('Standardmodul',40.,10.),
    ('Hochstrommodul',41.,14.),
    ('Hochvoltmodul',50.,11.)
]
def set_module_type(index):
    _,v,i=MODULE_TYPES[index]
    set_parameters(v,i)

def set_parameters(v,i):
    global VOC,ISC,A,RS,RP,I0,IPH,MEASURED
    VOC,ISC=float(v),float(i)
    MEASURED=None
    # Scale the reference equivalent circuit consistently in voltage and current.
    vs=VOC/40.; cs=ISC/10.
    A=1.65*vs; RS=.25*vs/cs; RP=400.*vs/cs
    # Calibrate exactly to open circuit and short circuit at full illumination.
    I0=(ISC+(ISC*RS-VOC)/RP)/(np.expm1(VOC/A)-np.expm1(ISC*RS/A))
    IPH=ISC+I0*np.expm1(ISC*RS/A)+ISC*RS/RP
set_module_type(1)

def csv_units(path):
    raw=Path(path).read_text(encoding='utf-8-sig')
    rows=[line.strip() for line in raw.splitlines() if line.strip() and not line.lstrip().startswith('#')]
    if not rows: raise ValueError('Die Datei ist leer.')
    sep=';' if ';' in rows[0] else '\t' if '\t' in rows[0] else ','
    header=next(csv.reader([rows[0]],delimiter=sep))
    def unit(text,base):
        match=re.search(r'(?<![a-zA-Z])m?'+base+r'(?![a-zA-Z])',text,re.I)
        if not match: return None
        return ('m' if match.group().lower().startswith('m') else '')+base
    return (unit(header[0],'V'),unit(header[1],'A')) if len(header)>=2 else (None,None)

def read_curve(path,voltage_unit=None,current_unit=None):
    """Read U in V and I in A, with optional header, comma/semicolon/tab delimiter."""
    raw=Path(path).read_text(encoding='utf-8-sig')
    rows=[line.strip() for line in raw.splitlines() if line.strip() and not line.lstrip().startswith('#')]
    if not rows: raise ValueError('Die Datei ist leer.')
    sep=';' if ';' in rows[0] else '\t' if '\t' in rows[0] else ','
    points=[]
    for n,row in enumerate(csv.reader(rows,delimiter=sep),1):
        if len(row)<2: raise ValueError(f'Zeile {n}: Zwei Spalten U und I erforderlich.')
        try: v,i=[float(x.strip().replace(',','.')) for x in row[:2]]
        except ValueError:
            if n==1 and row[0].strip().lower().startswith(('u','spannung','voltage')) and row[1].strip().lower().startswith(('i','strom','current')): continue
            raise ValueError(f'Zeile {n}: Ungültiger Messwert.')
        points.append((v,i))
    if len(points)<3: raise ValueError('Mindestens drei Messpunkte erforderlich.')
    a=np.asarray(sorted(points),dtype=float); u,i=a.T.copy()
    detected_u,detected_i=csv_units(path)
    voltage_unit=voltage_unit or detected_u or 'V'; current_unit=current_unit or detected_i or 'A'
    if voltage_unit not in ('V','mV') or current_unit not in ('A','mA'): raise ValueError('Unbekannte Einheit.')
    if voltage_unit=='mV': u*=.001
    if current_unit=='mA': i*=.001
    a=np.column_stack((u,i))
    if not np.all(np.isfinite(a)) or np.any(u<0) or np.any(i<0): raise ValueError('Nur endliche, nichtnegative Messwerte zulässig.')
    if np.any(np.diff(u)<=0): raise ValueError('Spannungswerte müssen eindeutig sein.')
    if abs(u[0])>1e-8 or abs(i[-1])>1e-8 or i[0]<=0 or u[-1]<=0: raise ValueError('Kurzschluss (U=0) und Leerlauf (I=0) müssen enthalten sein.')
    if np.any(np.diff(i)>1e-9*i[0]): raise ValueError('Der Strom muss mit zunehmender Spannung monoton fallen oder gleich bleiben.')
    if np.any(i[:-1]<=0): raise ValueError('I=0 darf erst am Leerlaufpunkt auftreten.')
    return u,i

def load_measured(path,voltage_unit=None,current_unit=None):
    global MEASURED
    u,i=read_curve(path,voltage_unit,current_unit)
    set_parameters(u[-1],i[0])
    MEASURED=(u,i)

def measured_voltage(i,g):
    # Empirical approximation: at fixed terminal voltage the photocurrent
    # changes by (g-1)*Isc. At g=1 the original points are retained.
    u,ref=MEASURED
    target=i+(1.-g)*ISC
    # Small strictly decreasing perturbation only for flat measured segments.
    rr=ref.copy()
    eps=ISC*1e-10
    for j in range(len(rr)-2,-1,-1):
        rr[j]=max(rr[j],rr[j+1]+eps)
    v=np.interp(target,rr[::-1],u[::-1])
    # Outside the measured range use the reference shunt slope and
    # the last measured slope. This is a model, not measured reverse data.
    high=target>rr[0]; low=target<rr[-1]
    slope=max((rr[-2]-rr[-1])/(u[-1]-u[-2]),1/RP)
    v=np.where(high,-(target-rr[0])*RP,v)
    v=np.where(low,u[-1]+(rr[-1]-target)/slope,v)
    return v

def substring(i,g,k,bypass):
    if MEASURED is not None:
        v=measured_voltage(i,g)/k
        return np.maximum(v,-VD) if bypass else v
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
    if MEASURED is not None:
        i=np.unique(np.r_[i,*[MEASURED[1]-(1.-g)*ISC for g in np.unique(gs)]])
    mask=np.broadcast_to(np.asarray(bypass,dtype=bool),gs.shape[:2])
    cache={}
    for a,string in enumerate(gs):
        v=np.zeros_like(i)
        for b,module in enumerate(string):
            for g in module:
                key=(float(g),k,bool(mask[a,b]))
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
    # Fit the native window to the available desktop where the backend permits it.
    manager=fig.canvas.manager
    window=getattr(manager,'window',None)
    try:
        if window is not None and hasattr(window,'showMaximized'):
            screen=window.screen()
            if screen is not None:
                area=screen.availableGeometry()
                manager.resize(max(480,area.width()-24),max(320,area.height()-80))
            window.showMaximized()
        elif window is not None and hasattr(window,'winfo_screenwidth'):
            width=window.winfo_screenwidth(); height=window.winfo_screenheight()
            manager.resize(int(width*.94),int(height*.83))
            try: window.state('zoomed')
            except Exception: pass
    except Exception:
        pass
    # Matplotlib axes use relative figure positions; scale text with the
    # available canvas as well, so reducing the window does not cause overlaps.
    def fit_fonts(event=None):
        from matplotlib.text import Text
        w,h=fig.canvas.get_width_height()
        scale=max(.55,min(1.35,w/(15*fig.dpi),h/(9*fig.dpi)))
        for text in fig.findobj(match=Text):
            if not hasattr(text,'_pv_base_fontsize'):
                text._pv_base_fontsize=text.get_fontsize()
            text.set_fontsize(text._pv_base_fontsize*scale)
        fig.canvas.draw_idle()
    fig.canvas.mpl_connect('resize_event',fit_fonts)
    fig.suptitle('Photovoltaik – Verschaltung, Teilverschattung und Bypassdioden',fontsize=17,y=.975)
    axc=fig.add_axes([.055,.57,.40,.29]); axi=fig.add_axes([.55,.665,.42,.205]); axp=fig.add_axes([.55,.205,.42,.225]);
    axlegend=fig.add_axes([.55,.47,.42,.145]); axlegend.axis('off')
    axlegend.set_zorder(10)
    diode_info=fig.text(.055,.54,'',fontsize=9,va='top',linespacing=1.5)
    fig.text(.055,.925,'1  Schaltung',fontsize=12,weight='bold')
    fig.text(.055,.900,'Modul: Licht einstellen | Strg + Klick: Vergleich | Diode: ein/aus',fontsize=10)
    fig.text(.055,.455,'2  Einstellungen',fontsize=12,weight='bold')
    fig.text(.55,.925,'3  Kennlinien',fontsize=12,weight='bold')
    state={'g':np.ones((4,8,1)), 'selected':(0,3,0),'busy':False,'data':None,'nm':4,'ns':1,'group':set(),'auto_mpp':True,'bypass':np.ones((4,8),dtype=bool)}
    state['g'][0,3,:]=1
    def slider(y,label,lo,hi,val,step): return Slider(fig.add_axes([.20,y,.23,.025]),label,lo,hi,valinit=val,valstep=step)
    counters=[]; count_text={}
    for y,key,label in [(.395,'nm','Module je String'),(.36,'ns','Parallele Strings')]:
        fig.text(.055,y+.012,label,va='center')
        minus=Button(fig.add_axes([.25,y,.032,.029],frameon=False),'−')
        count_text[key]=fig.text(.315,y+.015,str(state[key]),ha='center',va='center',weight='bold',fontsize=13)
        plus=Button(fig.add_axes([.35,y,.032,.029],frameon=False),'+')
        counters.append((key,minus,plus))
    sg=slider(.325,'Licht (%)',0,100,100,5)
    type_text=fig.text(.055,.286,'Modultyp (alle Module)',fontsize=10,weight='bold')
    custom_button=Button(fig.add_axes([.255,.283,.10,.027]),'Eigene Werte')
    import_button=Button(fig.add_axes([.36,.283,.105,.027]),'CSV laden')
    active_type=fig.text(.055,.157,'Aktiv: Standardmodul',fontsize=8,color='#34495e')
    type_radio=RadioButtons(fig.add_axes([.055,.174,.195,.106]),[f'{name} · {v:g} V / {i:g} A'.replace('.',',') for name,v,i in MODULE_TYPES]+['Benutzerdefiniert','CSV-Kennlinie'],active=1)
    type_radio.ax.set_axis_off()
    for label in type_radio.labels: label.set_fontsize(9)
    su=Slider(fig.add_axes([.65,.038,.215,.023]),'Spannung (V)',0,4*VOC,valinit=100,valstep=.5)
    mpp_button=Button(fig.add_axes([.915,.033,.055,.033]),'MPP')
    op_checks=CheckButtons(fig.add_axes([.55,.085,.42,.035]),['Arbeitspunkt anzeigen'],[True]); op_checks.ax.set_axis_off()
    op_info=fig.text(.55,.135,'',fontsize=8)
    group_info=fig.text(.055,.079,'',fontsize=8,color='#88468d')
    group_clear=Button(fig.add_axes([.30,.096,.15,.03]),'Vergleich zurücksetzen')
    checks=CheckButtons(fig.add_axes([.255,.185,.23,.095]),['Vergleich: alle ohne Bypass','Stringkennlinien','Modulkennlinien (gewählter String)'],[False,True,True])
    checks.ax.set_axis_off()
    for label in checks.labels: label.set_fontsize(8)
    all_bp=Button(fig.add_axes([.255,.158,.10,.023]),'Alle Dioden')
    no_bp=Button(fig.add_axes([.36,.158,.105,.023]),'Keine Dioden')
    names=['Einzelmodul','Reihe','Parallel']; buttons=[]
    for j,name in enumerate(names): buttons.append(Button(fig.add_axes([.055+j*.08,.096,.076,.03],frameon=False),name))
    fig.text(.055,.137,'Versuchsvorlagen',fontsize=11,weight='bold')
    reset=Button(fig.add_axes([.055,.038,.13,.03],frameon=False),'Alle unverschattet'); export=Button(fig.add_axes([.20,.038,.12,.03],frameon=False),'CSV exportieren')
    image_export=Button(fig.add_axes([.33,.038,.135,.03],frameon=False),'Diagrammexport')
    for btn in buttons+[reset,export,image_export,mpp_button,group_clear,custom_button,import_button,all_bp,no_bp]+[b for _,m,p in counters for b in (m,p)]:
        btn.color='#e2ebf3'; btn.hovercolor='#bfd6e8'; btn.ax.set_facecolor(btn.color); btn.label.set_fontsize(9)
        btn.ax.set_frame_on(True)
        for spine in btn.ax.spines.values(): spine.set_visible(False)
    info=fig.text(.055,.425,'',fontsize=9); status=fig.text(.055,.012,'',fontsize=9)
    def config(): return state['ns'],state['nm'],1
    def sync():
        s,m,t=state['selected']; ns,nm,k=config(); state['selected']=(min(s,ns-1),min(m,nm-1),min(t,k-1)); s,m,t=state['selected']; state['busy']=True; sg.set_val(100*state['g'][s,m,t]); state['busy']=False
    def draw(_=None):
        if state['busy']: return
        ns,nm,k=config(); s,m,t=state['selected']; g=state['g'][:ns,:nm,:k].copy(); compare,show_strings,show_modules=checks.get_status(); bp=state['bypass'][:ns,:nm].copy(); sd=False
        u_full=np.linspace(0,nm*VOC*1.035,2400); c_full=calculate(g,k,bp,sd,u_full); u=u_full.copy(); c=c_full.copy(); total=c.sum(axis=0); p=u*total
        # show generating quadrant; signed branch currents retained in sum
        valid=total>=-1e-8
        if not np.any(valid): valid[0]=True
        u=u[valid]; c=c[:,valid]; total=np.maximum(total[valid],0); p=u*total
        j=int(np.argmax(p)); show_op=op_checks.get_status()[0]
        if state['auto_mpp']:
            state['busy']=True; su.set_val(float(u[j])); state['busy']=False
        up=min(u[-1],su.val); ip=np.interp(up,u,total); pp=up*ip
        op_info.set_text(f'Betrieb: {up:.1f} V · {ip:.2f} A · {pp:.1f} W'.replace('.',',')+('  (MPP automatisch)' if state['auto_mpp'] else '  (Spannung manuell)') if show_op else 'Arbeitspunkt ausgeblendet; Bypassstatus am MPP.')
        chosen=sorted(b for a,b in state['group'] if a==s and b<nm)
        group_info.set_text('Vergleichsgruppe: '+(', '.join('M'+str(b+1) for b in chosen) if chosen else 'Strg + Klick auf Module desselben Strings'))
        for key,txt in count_text.items(): txt.set_text(str(state[key]))
        axc.clear()
        axc.set_title('Diode anklicken: dunkel = vorhanden, grün = leitet, grau gestrichelt = fehlt',fontsize=9)
        axc.set_xlim(-.65,nm+.4); axc.set_ylim(-.72,ns-.20); axc.invert_yaxis(); axc.set_aspect('equal',adjustable='box'); axc.axis('off')
        wire='#34495e'
        for a in range(ns):
            ia=np.interp(up if show_op else u[j],u,c[a])
            axc.plot([-.35,.05],[a,a],color=wire,lw=1.3)
            axc.text(-.43,a,f'S{a+1}',ha='right',va='center',fontsize=8)
            for b in range(nm):
                for d in range(k):
                    x=b+.05+d*.90/k; w=.90/k; mid=x+w/2; q=g[a,b,d]
                    selected=(a,b,d)==state['selected']; h=min(1.,w/.55)
                    in_group=(a,b) in state['group']; edge='#e68a00' if selected else '#88468d' if in_group else '#243d54'
                    axc.add_patch(Rectangle((x+.05*w,a-.19*h),.90*w,.38*h,facecolor=plt.cm.Blues(.12+.38*q),edgecolor=edge,lw=2 if selected or in_group else .7,zorder=1))
                    # Schematic photovoltaic source: unequal plates with incoming light arrows.
                    axc.plot([x,mid-.08*w],[a,a],color=wire,lw=1.4,zorder=2)
                    axc.plot([mid+.08*w,x+w],[a,a],color=wire,lw=1.4,zorder=2)
                    axc.plot([mid-.08*w]*2,[a-.065*h,a+.065*h],color=wire,lw=2,zorder=3)
                    axc.plot([mid+.08*w]*2,[a-.12*h,a+.12*h],color=wire,lw=2,zorder=3)
                    for dx in [-.28,-.04]:
                        axc.annotate('',xy=(mid+(dx+.15)*w,a-.025*h),xytext=(mid+dx*w,a-.145*h),arrowprops=dict(arrowstyle='->',color='#8a6500',lw=.8),zorder=4)
                    axc.text(mid,a+.145*h,f'{q*100:.0f} %',ha='center',va='center',fontsize=6 if k==3 or nm>5 else 8,zorder=4)
                    if in_group: axc.plot(mid,a-.23,'o',color='#88468d',ms=4)
                    if bp[a,b]:
                        active=substring(np.array([ia]),q,k,False)[0]<-VD
                        col='#15966b' if active else wire
                        yy=a+.30; half=min(.055,.18*w); l=mid-half; r=mid+half
                        axc.plot([x,x,l],[a,yy,yy],color=col,lw=1.7)
                        axc.plot([r,x+w,x+w],[yy,yy,a],color=col,lw=1.7)
                        axc.add_patch(Polygon([(l,yy-half),(l,yy+half),(r,yy)],closed=True,facecolor=col,edgecolor=col))
                        axc.plot([r,r],[yy-half*1.25,yy+half*1.25],color=col,lw=1.7)
                        for xx in (x,x+w): axc.plot(xx,a,'o',color=wire,ms=2)
                    else:
                        # Placeholder is only a click target, not a connected branch.
                        yy=a+.30; half=.055; l=mid-half; r=mid+half
                        axc.add_patch(Rectangle((mid-.16,yy-.085),.32,.17,fill=False,edgecolor='#a0a9b2',linestyle='--',lw=.8))
                        axc.add_patch(Polygon([(l,yy-half),(l,yy+half),(r,yy)],closed=True,fill=False,edgecolor='#a0a9b2',linestyle='--'))
                        axc.plot([r,r],[yy-half*1.25,yy+half*1.25],color='#a0a9b2',ls='--',lw=1.)
                axc.plot([b+.95,b+1.05 if b<nm-1 else nm+.05],[a,a],color=wire,lw=1.3)
                if a==0: axc.text(b+.5,a-.30,f'M{b+1}',ha='center',fontsize=8)
        axc.plot([-.35,-.35],[0,ns-1],color=wire); axc.plot([nm+.05,nm+.05],[0,ns-1],color=wire)
        axc.plot([-.35,-.35],[-.23,0],color=wire); axc.plot([nm+.05,nm+.05],[-.23,0],color=wire)
        axc.plot([-.35,nm+.05],[-.23,-.23],'o',mfc='white',mec=wire,ms=5)
        axc.text(-.35,-.35,'−',ha='center',weight='bold'); axc.text(nm+.05,-.35,'+',ha='center',weight='bold')
        info.set_text(f'Auswahl: S{s+1}, M{m+1} | G = {state["g"][s,m,t]*1000:.0f} W/m² | Bypass: '+('ja' if bp[s,m] else 'nein'))
        # The bypass diode conducts when the unprotected module voltage
        # at the actual string current falls below -VD.
        ia_sel=float(np.interp(up if show_op else u[j],u,c[s]))
        q_sel=float(g[s,m,0])
        lo,hi=-ISC,ISC*1.15
        for _ in range(35):
            mid=(lo+hi)/2
            if substring(np.array([mid]),q_sel,1,False)[0]>-VD: lo=mid
            else: hi=mid
        threshold=(lo+hi)/2
        conducting=bool(bp[s,m] and substring(np.array([ia_sel]),q_sel,1,False)[0]<-VD)
        fmt_a=lambda value:f'{value:.3g}'.replace('.',',')
        diode_info.set_text(
            f'Bypass am ausgewählten Modul S{s+1} / M{m+1}: '+('leitet' if conducting else 'sperrt' if bp[s,m] else 'nicht vorhanden')+
            f'\nStringstrom: {fmt_a(ia_sel)} A  |  Einsatzgrenze: ca. {fmt_a(threshold)} A'+
            '\nDie Diode leitet, wenn der Stringstrom die Einsatzgrenze überschreitet.')
        for ax,y,label in [(axi,total,'$I$ in A'),(axp,p,'$P$ in W')]:
            ax.clear(); ax.plot(u,y,color='#1269a0',lw=2.3,label='Gesamtkennlinie',zorder=2); ax.set(xlabel='$U$ in V',ylabel=label,xlim=(0,nm*VOC*1.035)); ax.grid(alpha=.25); ax.set_ylim(bottom=0); ax.axvline(up,color='.45',ls=':') if show_op else None; ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',','))); ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
        # Equal illumination / identical strings have coincident curves; combine their labels.
        def grouped(keys):
            groups={}
            for idx,key in enumerate(keys): groups.setdefault(key,[]).append(idx)
            return groups
        def component_curve(x,y,label,color,style):
            # Include the exact zero crossing, rather than a false horizontal tail.
            idx=np.flatnonzero(y>=0)
            if not len(idx): return
            last=idx[-1]; xx=x[:last+1]; yy=y[:last+1]
            if last+1<len(x) and y[last+1]<0:
                root=x[last]+(x[last+1]-x[last])*y[last]/(y[last]-y[last+1])
                xx=np.r_[xx,root]; yy=np.r_[yy,0.]
            axi.plot(xx,yy,ls=style,lw=1.6,color=color,label=label,zorder=3)
            axp.plot(xx,xx*yy,ls=style,lw=1.6,color=color,label=label,zorder=3)
        if show_strings and ns>1:
            for n,ids in enumerate(grouped([tuple(sorted(zip(row[:,0],bp[a]))) for a,row in enumerate(g)]).values()):
                label='String '+', '.join(str(i+1) for i in ids)
                if len(ids)>1: label+=' (identisch)'
                component_curve(u_full,c_full[ids[0]],label,['#8b4ca5','#16877e','#b16c17','#ad4963'][n],'--')
        if show_modules and nm>1:
            um=np.linspace(0,VOC*1.035,1200)
            for n,(light,ids) in enumerate(grouped([float(q) for q in g[s,:,0]]).items()):
                label='S'+str(s+1)+' · M'+', M'.join(str(i+1) for i in ids)+f' ({light*100:.0f} %)'
                im=calculate(np.array([[[light]]]),1,False,False,um)[0]
                component_curve(um,im,label,plt.cm.Dark2(n%8),':')
        if len(chosen)>1:
            ug=np.linspace(0,len(chosen)*VOC*1.035,1600)
            ig=calculate(g[s:s+1,chosen,:],1,bp[s:s+1,chosen],False,ug)[0]
            component_curve(ug,ig,'Auswahl: '+ ' + '.join('M'+str(b+1) for b in chosen),'#88468d','-')
        elif len(chosen)==1 and (not show_modules or nm==1):
            ug=np.linspace(0,VOC*1.035,1200)
            ig=calculate(g[s:s+1,chosen,:],1,bp[s:s+1,chosen],False,ug)[0]
            component_curve(ug,ig,'Auswahl: M'+str(chosen[0]+1),'#88468d','-')
        if compare:
            cc=calculate(g,k,False,sd,u_full).sum(axis=0)
            component_curve(u_full,cc,'Alle ohne Bypass','#c16b25','-.')
        # Keep the generating-quadrant view, including the individual curve end points.
        for ax in (axi,axp):
            # set_ylim disables automatic autoscaling: derive limits explicitly
            # from every visible curve in data coordinates.
            xmax=nm*VOC*1.035
            ymax=0.
            for line in ax.lines:
                if not line.get_visible() or line.get_transform()!=ax.transData:
                    continue
                xx=np.asarray(line.get_xdata(),dtype=float)
                yy=np.asarray(line.get_ydata(),dtype=float)
                valid=np.isfinite(xx)&np.isfinite(yy)&(xx>=0)&(xx<=xmax)
                if np.any(valid): ymax=max(ymax,float(np.max(yy[valid])))
            ax.set_ylim(0,1.10*ymax if ymax>0 else 1.)
        for h in peaks(p):
            if h!=j: axp.plot(u[h],p[h],'o',mfc='white',mec='#1269a0'); axp.annotate('lokales Maximum',(u[h],p[h]),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8)
        axp.plot(u[j],p[j],'o',color='#25936a',label='Globaler MPP')
        if show_op:
            axi.plot(up,ip,'ko',ms=5,label='Arbeitspunkt'); axp.plot(up,pp,'ko',ms=5,label='Arbeitspunkt')
        # One shared legend, completely outside both graph areas.
        axlegend.clear(); axlegend.axis('off')
        handles,labels=axp.get_legend_handles_labels()
        axlegend.text(0,1,'Legende für beide Diagramme',transform=axlegend.transAxes,va='top',fontsize=9,weight='bold')
        # Reserve a separate area between the graphs, never overlay a curve.
        axlegend.legend(handles,labels,loc='upper left',bbox_to_anchor=(0,.84),
                        ncol=2,fontsize=7 if len(labels)<=10 else 6,
                        frameon=False,handlelength=2.2,columnspacing=.8,
                        labelspacing=.3,borderaxespad=0.)
        fmt=lambda x:f'{x:.1f}'.replace('.',',')
        axi.set_title('Strom-Spannungs-Kennlinie (I-U)',fontsize=10)
        axp.set_title(f'Leistungskennlinie (P-U) | MPP: {fmt(p[j])} W bei {fmt(u[j])} V',fontsize=10)
        su.valtext.set_text(f'{fmt(up)} V')
        state['data']=(u,total,p,c); fit_fonts()
    def shade(v):
        if state['busy']: return
        s,m,t=state['selected']; k=config()[2]; state['g'][s,m,:] = v/100 if k==1 else state['g'][s,m,:]; state['g'][s,m,t]=v/100; draw()
    def click(e):
        if e.inaxes!=axc or e.xdata is None: return
        ns,nm,k=config(); x,y=e.xdata,e.ydata; a=int(round(y)); b=int(np.floor(x)); d=int(np.floor((x-b-.05)/.90*k));
        if e.button!=1: return
        if 0<=a<ns and 0<=b<nm and abs(x-(b+.5))<=.19 and abs(y-(a+.30))<=.09:
            state['bypass'][a,b]=not state['bypass'][a,b]; draw(); return
        if 0<=a<ns and 0<=b<nm and 0<=d<k and abs(y-a)<.21:
            old_s=state['selected'][0]
            if a!=old_s: state['group'].clear()
            state['selected']=(a,b,d)
            if e.key and ('ctrl' in e.key or 'control' in e.key):
                if (a,b) in state['group']: state['group'].remove((a,b))
                else: state['group'].add((a,b))
            sync(); draw()
    def changed(_):
        if not state["busy"]: sync(); draw()
    def resize_voltage():
        state['busy']=True; su.valmax=state['nm']*VOC*1.035; su.ax.set_xlim(0,su.valmax); su.set_val(min(su.val,su.valmax)); state['busy']=False
    def count(key,delta):
        state[key]=max(1,min(8 if key=='nm' else 4,state[key]+delta)); state['group']={(a,b) for a,b in state['group'] if a<state['ns'] and b<state['nm']}; resize_voltage(); sync(); draw()
    def preset(idx):
        state['busy']=True; state['g'][:]=1; state['bypass'][:]=True; state['group'].clear(); state['auto_mpp']=True; nm,ns=[(1,1),(4,1),(1,3)][idx]; state['nm']=nm; state['ns']=ns; state['selected']=(0,nm-1,0)
        state['busy']=False; resize_voltage(); sync(); draw()
    def clear(_): state['g'][:]=1; sync(); draw()
    def save(_):
        u,i,p,c=state['data']; path=Path.cwd()/'pv_messwerte.csv'
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f,delimiter=';'); w.writerow(['U (V)','I (A)','P (W)']+[f'I String {a+1} (A)' for a in range(len(c))]); w.writerows([[f'{v:.5f}'.replace('.',',') for v in row] for row in np.column_stack([u,i,p,c.T])])
        status.set_text(f'Gespeichert: {path}'); fig.canvas.draw_idle()
    for key,minus,plus in counters:
        minus.on_clicked(lambda _,key=key:count(key,-1)); plus.on_clicked(lambda _,key=key:count(key,1))
    state['type_idx']=1; state['custom_values']=None; state['csv_path']=None; state['csv_units']=None
    def select_radio(idx):
        old=type_radio.eventson; type_radio.eventson=False
        try: type_radio.set_active(idx)
        finally: type_radio.eventson=old
    def change_type(label):
        if label=='Benutzerdefiniert':
            if state['custom_values'] is None: custom_values(None)
            else: apply_custom(*state['custom_values'])
        elif label=='CSV-Kennlinie':
            if state['csv_path'] is None: import_csv(None)
            else:
                try: apply_csv(state['csv_path'],state['csv_units'])
                except (ValueError,OSError): import_csv(None)
        else:
            idx=[item[0] for item in MODULE_TYPES].index(label.split(' · ')[0])
            set_module_type(idx); state['type_idx']=idx; status.set_text(''); active_type.set_text('Aktiv: '+MODULE_TYPES[idx][0]); resize_voltage(); draw()
        select_radio(state['type_idx'])
    def dialog_root():
        import tkinter as tk
        root=tk.Tk(); root.withdraw(); root.attributes('-topmost',True); return root
    def custom_values(_):
        import tkinter as tk
        from tkinter import ttk, simpledialog, messagebox

        class ModuleDialog(simpledialog.Dialog):
            def body(self, master):
                from matplotlib.figure import Figure
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from PIL import Image, ImageTk
                from tkinter import font as tkfont
                style=ttk.Style(master)
                bg=style.lookup('TLabel','background') or master.cget('background')
                dpi=master.winfo_fpixels('1i')
                size=abs(tkfont.nametofont('TkDefaultFont').actual('size'))
                self.math_labels=[]
                for row,caption in enumerate([r'Leerlaufspannung $U_0$ in V:',r'Kurzschlussstrom $I_K$ in A:']):
                    label_fig=Figure(figsize=(2.65,.25),dpi=dpi,facecolor=bg)
                    label_fig.text(.01,.5,caption,va='center',fontsize=size,fontfamily='DejaVu Sans')
                    canvas=FigureCanvasAgg(label_fig); canvas.draw()
                    photo=ImageTk.PhotoImage(Image.fromarray(np.asarray(canvas.buffer_rgba()).copy()),master=master)
                    self.math_labels.append(photo)
                    ttk.Label(master,image=photo).grid(row=row,column=0,sticky='w',padx=8,pady=4)
                self.voltage=ttk.Entry(master,width=16)
                self.current=ttk.Entry(master,width=16)
                self.voltage.grid(row=0,column=1,padx=8,pady=6)
                self.current.grid(row=1,column=1,padx=8,pady=6)
                v0,i0=state['custom_values'] or (VOC,ISC)
                self.voltage.insert(0,f'{v0:g}'.replace('.',','))
                self.current.insert(0,f'{i0:g}'.replace('.',','))
                ttk.Label(master,text='Dezimalkomma oder Dezimalpunkt möglich.').grid(row=2,column=0,columnspan=2,sticky='w',padx=8,pady=6)
                self.voltage.bind('<FocusIn>',lambda e:self.voltage.selection_range(0,'end'))
                self.current.bind('<FocusIn>',lambda e:self.current.selection_range(0,'end'))
                return self.voltage

            def buttonbox(self):
                box=ttk.Frame(self)
                ttk.Button(box,text='OK',width=12,command=self.ok).pack(side='left',padx=5,pady=5)
                ttk.Button(box,text='Abbrechen',width=12,command=self.cancel).pack(side='left',padx=5,pady=5)
                self.bind('<Return>',self.ok)
                self.bind('<Escape>',self.cancel)
                box.pack()

            def validate(self):
                for entry,minimum,name in [(self.voltage,.01,'Leerlaufspannung U₀'),(self.current,.001,'Kurzschlussstrom')]:
                    try:
                        number=float(entry.get().strip().replace(',','.'))
                        if not np.isfinite(number) or not minimum<=number<=1000:
                            raise ValueError()
                    except ValueError:
                        messagebox.showerror('Ungültige Eingabe',f'{name}: Bitte eine Zahl zwischen {minimum:g} und 1000 eingeben.'.replace('.',','),parent=self)
                        entry.focus_set()
                        return False
                return True

            def apply(self):
                self.result=(float(self.voltage.get().strip().replace(',','.')),
                             float(self.current.get().strip().replace(',','.')))

        root=dialog_root()
        try:
            dialog=ModuleDialog(root,title='Benutzerdefiniertes Solarmodul')
            result=dialog.result
        finally:
            root.destroy()
        if result is None:
            select_radio(state['type_idx']); return
        apply_custom(*result)
    def apply_custom(value,current):
        set_parameters(value,current)
        state['custom_values']=(value,current); state['type_idx']=4; select_radio(4)
        active_type.set_text(f'Aktiv: Benutzerdefiniert ({value:g} V / {current:g} A)'.replace('.',','))
        status.set_text('Eigene Werte: Kennlinienform aus dem Referenzmodell skaliert.')
        resize_voltage(); draw()
    def import_csv(_):
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog, ttk
        root=dialog_root()
        try:
            filename=filedialog.askopenfilename(parent=root,title='Modulkennlinie: U (V), I (A)',filetypes=[('CSV','*.csv'),('Text','*.txt'),('Alle Dateien','*.*')])
            if not filename:
                select_radio(state['type_idx']); return
            try:
                detected=csv_units(filename)
                class UnitsDialog(simpledialog.Dialog):
                    def body(self,master):
                        ttk.Label(master,text='Einheiten der CSV-Spalten bestätigen:').grid(row=0,column=0,columnspan=2,padx=10,pady=8)
                        self.v=tk.StringVar(master,value=detected[0] or 'V')
                        self.i=tk.StringVar(master,value=detected[1] or 'A')
                        for row,label,var,values,found in [(1,'Spannung',self.v,('V','mV'),detected[0]),(2,'Stromstärke',self.i,('A','mA'),detected[1])]:
                            ttk.Label(master,text=label+(' (erkannt)' if found else ' (bitte prüfen)')).grid(row=row,column=0,sticky='w',padx=8,pady=5)
                            ttk.Combobox(master,textvariable=var,values=values,state='readonly',width=7).grid(row=row,column=1,padx=8,pady=5)
                    def apply(self): self.result=(self.v.get(),self.i.get())
                    def buttonbox(self):
                        box=ttk.Frame(self); box.pack()
                        ttk.Button(box,text='OK',command=self.ok).pack(side='left',padx=5,pady=5)
                        ttk.Button(box,text='Abbrechen',command=self.cancel).pack(side='left',padx=5,pady=5)
                        self.bind('<Return>',self.ok); self.bind('<Escape>',self.cancel)
                units=UnitsDialog(root,title='CSV-Einheiten').result
                if units is None:
                    select_radio(state['type_idx']); return
                apply_csv(filename,units)
            except (ValueError,OSError) as exc:
                messagebox.showerror('CSV konnte nicht geladen werden',str(exc),parent=root); select_radio(state['type_idx']); return
        finally: root.destroy()
    def apply_csv(filename,units=None):
        units=units or tuple(x or default for x,default in zip(csv_units(filename),('V','A')))
        load_measured(filename,*units)
        state['csv_units']=units; state['csv_path']=filename; state['type_idx']=5; select_radio(5)
        active_type.set_text('Aktiv: CSV · '+Path(filename).stem[:28])
        status.set_text(f'CSV: {units[0]} / {units[1]} → V / A; 100 % = Messbedingungen; Verschattung modelliert.')
        resize_voltage(); draw()
    type_radio.on_clicked(change_type)
    custom_button.on_clicked(custom_values); import_button.on_clicked(import_csv)
    def export_diagrams(_):
        import tkinter as tk
        from tkinter import ttk, simpledialog, filedialog, messagebox
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        class ExportDialog(simpledialog.Dialog):
            def body(self,master):
                self.mode=tk.StringVar(master,value='both')
                self.legend=tk.BooleanVar(master,value=True)
                self.op=tk.BooleanVar(master,value=True)
                self.details=tk.BooleanVar(master,value=True)
                for label,value in [('Beide Diagramme','both'),('Strom-Spannungs-Kennlinie','iu'),('Leistungskennlinie','pu')]:
                    ttk.Radiobutton(master,text=label,variable=self.mode,value=value).pack(anchor='w',padx=12,pady=4)
                for label,var in [('Legende',self.legend),('Arbeitspunkt (falls eingeblendet)',self.op),('Moduldaten und Bestrahlung',self.details)]:
                    ttk.Checkbutton(master,text=label,variable=var).pack(anchor='w',padx=12,pady=4)
            def apply(self):
                self.result=(self.mode.get(),self.legend.get(),self.op.get(),self.details.get())
            def buttonbox(self):
                box=ttk.Frame(self); box.pack()
                ttk.Button(box,text='Weiter',command=self.ok).pack(side='left',padx=5,pady=5)
                ttk.Button(box,text='Abbrechen',command=self.cancel).pack(side='left',padx=5,pady=5)
                self.bind('<Return>',self.ok); self.bind('<Escape>',self.cancel)
        root=dialog_root()
        try:
            choice=ExportDialog(root,title='Diagramme als PNG exportieren').result
            if choice is None: return
            mode,legend,show_point,details=choice
            filename=filedialog.asksaveasfilename(parent=root,title='Diagramm speichern',defaultextension='.png',filetypes=[('PNG-Bild','*.png')],initialfile={'both':'pv_diagramme.png','iu':'pv_iu_kennlinie.png','pu':'pv_pu_kennlinie.png'}[mode])
            if not filename: return
            sources=[axi,axp] if mode=='both' else [axi if mode=='iu' else axp]
            # Create an independent export figure: no buttons, sliders or screenshots.
            ns,nm,k=config()
            metadata=[]
            if details:
                metadata=[active_type.get_text(),f'{nm} Module je String | {ns} parallele Strings']
                for a in range(ns):
                    vals=', '.join(f'M{b+1}: {state["g"][a,b,0]*100:.0f} %'+(' (ohne D)' if not state['bypass'][a,b] else '') for b in range(nm))
                    metadata.append(f'String {a+1}: '+vals)
            h=3.65*len(sources)+.6+(.23*len(metadata) if details else 0)
            out=Figure(figsize=(10,h),facecolor='white',layout='constrained')
            FigureCanvasAgg(out)
            if metadata: out.suptitle('\n'.join(metadata),fontsize=9)
            axes=out.subplots(len(sources),1,squeeze=False).ravel()
            for source,target in zip(sources,axes):
                for line in source.lines:
                    if not line.get_visible(): continue
                    label=line.get_label()
                    if label=='Arbeitspunkt' and not show_point: continue
                    if line.get_transform()!=source.transData:
                        if show_point and line.get_linestyle()==':' and label.startswith('_'):
                            target.axvline(float(line.get_xdata()[0]),color=line.get_color(),ls=':',lw=1)
                        continue
                    target.plot(line.get_xdata(),line.get_ydata(),color=line.get_color(),linestyle=line.get_linestyle(),linewidth=line.get_linewidth(),marker=line.get_marker(),markersize=line.get_markersize(),markerfacecolor=line.get_markerfacecolor(),markeredgecolor=line.get_markeredgecolor(),label=label,zorder=line.get_zorder())
                for annotation in source.texts:
                    if annotation.get_text()=='lokales Maximum':
                        target.annotate(annotation.get_text(),annotation.xy,xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8)
                target.set(xlabel=source.get_xlabel(),ylabel=source.get_ylabel(),title=source.get_title(),xlim=source.get_xlim(),ylim=source.get_ylim())
                target.grid(alpha=.25)
                target.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
                target.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
            if legend:
                handles,labels=axes[-1].get_legend_handles_labels()
                if handles:
                    # Place the legend outside the axes, reserve room via constrained layout.
                    axes[-1].legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3,fontsize=8,frameon=False)
            try:
                out.savefig(filename,dpi=300,bbox_inches='tight',pad_inches=.15)
            except (OSError,ValueError) as exc:
                messagebox.showerror('Export fehlgeschlagen',str(exc),parent=root); return
            status.set_text('PNG gespeichert: '+Path(filename).name)
            fig.canvas.draw_idle()
        finally: root.destroy()
    image_export.on_clicked(export_diagrams)
    def manual_voltage(_):
        if not state['busy']: state['auto_mpp']=False; draw()
    def set_mpp(_):
        state['auto_mpp']=True; draw()
    def clear_group(_):
        state['group'].clear(); draw()
    def set_all_bypass(value):
        state['bypass'][:]=value; draw()
    all_bp.on_clicked(lambda _:set_all_bypass(True)); no_bp.on_clicked(lambda _:set_all_bypass(False))
    mpp_button.on_clicked(set_mpp); group_clear.on_clicked(clear_group); op_checks.on_clicked(draw)
    sg.on_changed(shade); su.on_changed(manual_voltage); checks.on_clicked(draw); fig.canvas.mpl_connect('button_press_event',click)
    for j,b in enumerate(buttons): b.on_clicked(lambda _,j=j:preset(j))
    reset.on_clicked(clear); export.on_clicked(save); resize_voltage(); draw(); fit_fonts(); plt.show()
if __name__=='__main__': main()
