import os, re, sys, cv2, math, time, shutil, threading, subprocess, tempfile, numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw

TITLE = 'MotionTrack PC'

def create_cv_tracker():
    """Prefer CSRT for reliability; fall back to a fast tracker on smaller builds."""
    names=('TrackerCSRT_create','TrackerKCF_create')
    for namespace in (cv2, getattr(cv2,'legacy',None)):
        if namespace is None: continue
        for name in names:
            factory=getattr(namespace,name,None)
            if factory:
                try:return factory()
                except Exception:pass
    flow=OpticalFlowBoxTracker()
    if hasattr(cv2,'goodFeaturesToTrack') and hasattr(cv2,'calcOpticalFlowPyrLK'):return flow
    for namespace in (cv2,getattr(cv2,'legacy',None)):
        factory=getattr(namespace,'TrackerMIL_create',None) if namespace is not None else None
        if factory:
            try:return factory()
            except Exception:pass
    raise RuntimeError('Bản OpenCV này thiếu tracker và optical flow.')

def safe_box(box,fw,fh):
    x,y,w,h=[int(round(v)) for v in box]
    x=max(0,min(fw-2,x)); y=max(0,min(fh-2,y))
    w=max(2,min(fw-x,w)); h=max(2,min(fh-y,h))
    return x,y,w,h

def next_output_name(folder, base='tracking', ext='.mp4'):
    """Return the next non-colliding filename (e.g. tracking.mp4, tracking2.mp4, ...)."""
    folder=folder or '.'
    candidate=f'{base}{ext}'
    if not os.path.exists(os.path.join(folder,candidate)):
        return candidate
    m=re.match(r'^(.*?)(\d+)$',base)
    if m and m.group(1):
        stem,n=m.group(1),int(m.group(2))+1
    else:
        stem=f'{base}_' if base.isdigit() else base
        n=2
    while os.path.exists(os.path.join(folder,f'{stem}{n}{ext}')):
        n+=1
    return f'{stem}{n}{ext}'

def color_signature(frame,box):
    x,y,w,h=safe_box(box,frame.shape[1],frame.shape[0])
    # Favor the torso where clothing colors distinguish the selected player.
    xa=x+int(w*.15); xb=max(xa+1,x+int(w*.85)); ya=y+int(h*.20); yb=max(ya+1,y+int(h*.78))
    patch=frame[ya:yb,xa:xb]
    if patch.size==0:return None
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256])
    return cv2.normalize(hist,None,0,1,cv2.NORM_MINMAX)

def hist_similarity(a,b):
    if a is None or b is None:return 0.0
    return max(0.0,float(cv2.compareHist(a,b,cv2.HISTCMP_CORREL)))

def overlaps_mask(box,mask_boxes):
    x,y,w,h=box; cx=x+w/2; cy=y+h/2
    for mx,my,mw,mh in mask_boxes:
        if mx<=cx<=mx+mw and my<=cy<=my+mh:return True
        inter=max(0,min(x+w,mx+mw)-max(x,mx))*max(0,min(y+h,my+mh)-max(y,my))
        if inter/max(1,min(w*h,mw*mh))>.35:return True
    return False

def overlap_fraction(a,b):
    ax,ay,aw,ah=a; bx,by,bw,bh=b
    inter=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    return inter/max(1,min(aw*ah,bw*bh))

def draw_icon_mask(frame,box,icon):
    """Opaque sticker mask used both in AI scan frames and exported video."""
    x,y,w,h=safe_box(box,frame.shape[1],frame.shape[0]); rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    im=Image.fromarray(rgb); d=ImageDraw.Draw(im); pad=max(1,int(min(w,h)*.025)); rect=(x+pad,y+pad,x+w-pad,y+h-pad)
    palette={'Mặt cười':(255,201,25),'Ngôi sao':(58,92,221),'Tia chớp':(151,65,194)}
    fill=palette.get(icon,(255,201,25)); d.rounded_rectangle(rect,radius=max(3,int(min(w,h)*.08)),fill=fill,outline=(255,255,255),width=max(2,int(min(w,h)*.018)))
    cx=x+w/2; cy=y+h/2; r=max(4,min(w,h)*.33)
    if icon=='Mặt cười':
        d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=(255,231,94),outline=(42,34,16),width=max(2,int(r*.08)))
        er=max(2,int(r*.10)); d.ellipse((cx-r*.38-er,cy-r*.28-er,cx-r*.38+er,cy-r*.28+er),fill=(28,25,20)); d.ellipse((cx+r*.38-er,cy-r*.28-er,cx+r*.38+er,cy-r*.28+er),fill=(28,25,20))
        d.arc((cx-r*.45,cy-r*.08,cx+r*.45,cy+r*.55),5,175,fill=(28,25,20),width=max(2,int(r*.10)))
    elif icon=='Ngôi sao':
        pts=[]
        for j in range(10):
            a=-math.pi/2+j*math.pi/5; rr=r if j%2==0 else r*.45; pts.append((cx+math.cos(a)*rr,cy+math.sin(a)*rr))
        d.polygon(pts,fill=(255,226,54),outline=(255,255,255))
    else:
        pts=[(cx-r*.12,cy-r),(cx+r*.42,cy-r*.1),(cx+r*.12,cy-r*.1),(cx+r*.25,cy+r),(cx-r*.42,cy+r*.05),(cx-r*.1,cy+r*.05)]
        d.polygon(pts,fill=(255,239,79),outline=(255,255,255))
    return cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)

def draw_percent_column(frame,percentage,corner):
    """Draw a fixed vertical percentage meter in an output-frame corner."""
    h,w=frame.shape[:2]; percentage=max(0,min(100,int(percentage)))
    scale=max(.65,min(1.6,min(w/900,h/600)))
    margin=max(12,int(22*scale)); panel_w=max(58,int(76*scale)); panel_h=max(150,int(198*scale))
    x=margin if 'trái' in corner.lower() else w-panel_w-margin
    y=margin if 'trên' in corner.lower() else h-panel_h-margin
    x=max(0,min(w-panel_w,x)); y=max(0,min(h-panel_h,y))
    layer=frame.copy()
    cv2.rectangle(layer,(x,y),(x+panel_w,y+panel_h),(20,24,30),-1)
    frame=cv2.addWeighted(layer,.78,frame,.22,0)
    border=max(1,int(2*scale)); cv2.rectangle(frame,(x,y),(x+panel_w,y+panel_h),(220,228,235),border)
    label=f'{percentage}%'; font=cv2.FONT_HERSHEY_SIMPLEX; font_scale=.62*scale; thick=max(1,int(2*scale))
    (tw,th),_=cv2.getTextSize(label,font,font_scale,thick)
    cv2.putText(frame,label,(x+(panel_w-tw)//2,y+max(th+8,int(33*scale))),font,font_scale,(255,255,255),thick,cv2.LINE_AA)
    bx=x+max(12,int(17*scale)); by=y+max(48,int(57*scale)); bw=panel_w-2*(bx-x); bh=panel_h-(by-y)-max(13,int(18*scale))
    cv2.rectangle(frame,(bx,by),(bx+bw,by+bh),(70,78,86),-1)
    fill_h=int(bh*percentage/100)
    if fill_h:
        cv2.rectangle(frame,(bx+2,by+bh-fill_h),(bx+bw-2,by+bh-2),(0,210,220),-1)
    for tick in (25,50,75):
        yy=by+bh-int(bh*tick/100)
        cv2.line(frame,(bx,yy),(bx+bw,yy),(180,190,198),max(1,int(scale)),cv2.LINE_AA)
    return frame

class OpticalFlowBoxTracker:
    """Lightweight frame-to-frame motion tracker used between AI detections."""
    def init(self,frame,box):
        self.box=tuple(int(v) for v in box); self.prev=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); self.points=None; self._seed(self.prev)
        return True
    def _seed(self,gray):
        x,y,w,h=safe_box(self.box,gray.shape[1],gray.shape[0]); mask=np.zeros_like(gray)
        mask[y:y+h,x:x+w]=255
        self.points=cv2.goodFeaturesToTrack(gray,maxCorners=80,qualityLevel=.015,minDistance=4,mask=mask,blockSize=7)
    def update(self,frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if self.points is None or len(self.points)<5:self.prev=gray; self._seed(gray); return False,self.box
        nxt,status,_=cv2.calcOpticalFlowPyrLK(self.prev,gray,self.points,None,winSize=(31,31),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.03))
        if nxt is None or status is None:self.prev=gray; self._seed(gray); return False,self.box
        good0=self.points[status.ravel()==1].reshape(-1,2); good1=nxt[status.ravel()==1].reshape(-1,2)
        if len(good1)<5:self.prev=gray; self._seed(gray); return False,self.box
        delta=np.median(good1-good0,axis=0); x,y,w,h=self.box; fw=gray.shape[1]; fh=gray.shape[0]
        self.box=safe_box((x+delta[0],y+delta[1],w,h),fw,fh); x,y,w,h=self.box
        inside=(good1[:,0]>=x)&(good1[:,0]<=x+w)&(good1[:,1]>=y)&(good1[:,1]<=y+h)
        self.points=good1[inside].astype(np.float32).reshape(-1,1,2); self.prev=gray
        if len(self.points)<20:self._seed(gray)
        return True,self.box

class MotionTrackApp:
    def __init__(self, root, source=None):
        self.root=root; root.title(TITLE)
        sw=root.winfo_screenwidth(); sh=root.winfo_screenheight()
        w=min(1320,max(960,sw-32)); h=min(760,max(560,sh-76))
        root.geometry(f'{w}x{h}+{(sw-w)//2}+{max(0,(sh-h)//2-16)}')
        root.minsize(min(960,sw-20),min(540,sh-60))
        self.cap=None; self.path=''; self.frame=None; self.photo=None; self.roi=None; self.cover_rois=[]; self.drag=None
        self.fps=30; self.total=0; self.pos=0; self.playing=False; self.busy=False; self.cancel_flag=False; self.worker_done=''; self.progress_msg=''; self.progress_pct=0.0; self.save_dir=None; self.save_base='tracking'; self.scale=1; self.offset=(0,0)
        self.status=tk.StringVar(value='Mở video, chọn thời điểm có người rõ, rồi kéo chuột khoanh người đó.')
        self.selection_mode=tk.StringVar(value='Bám theo người'); self.icon_choice=tk.StringVar(value='Mặt cười')
        self.show_percent=tk.BooleanVar(value=False); self.percent_value=tk.StringVar(value='75'); self.percent_corner=tk.StringVar(value='Trên phải')
        self._ui()
        root.protocol('WM_DELETE_WINDOW',self.on_close)
        if source and os.path.isfile(source): self.open_video(source)

    def _ui(self):
        self.root.configure(bg='#17191d')
        bar=tk.Frame(self.root,bg='#22262b',padx=10,pady=8); bar.pack(fill='x')
        for label,cmd in [('Mở video',self.choose),('▶ Phát / Dừng',self.toggle_play),('Chọn lại người',self.clear_roi)]:
            tk.Button(bar,text=label,command=cmd,bg='#343a40',fg='white',relief='flat',padx=12,pady=7).pack(side='left',padx=4)
        tk.Label(bar,text='Khung xuất',fg='white',bg='#22262b').pack(side='left',padx=(22,5))
        self.aspect=ttk.Combobox(bar,state='readonly',width=12,values=['Dọc 9:16','Vuông 1:1','Ngang 16:9']); self.aspect.current(0); self.aspect.pack(side='left')
        tk.Label(bar,text='Zoom',fg='white',bg='#22262b').pack(side='left',padx=(14,4))
        self.zoom=tk.DoubleVar(value=1.7); tk.Scale(bar,from_=1.0,to=3.0,resolution=.1,orient='horizontal',length=130,variable=self.zoom,bg='#22262b',fg='white',highlightthickness=0).pack(side='left')
        tk.Label(bar,text='Mượt',fg='white',bg='#22262b').pack(side='left',padx=(12,4))
        self.smooth=tk.DoubleVar(value=.82); tk.Scale(bar,from_=.2,to=.97,resolution=.01,orient='horizontal',length=120,variable=self.smooth,bg='#22262b',fg='white',highlightthickness=0).pack(side='left')
        tk.Label(bar,text='Giây',fg='white',bg='#22262b').pack(side='left',padx=(12,4))
        self.duration=tk.StringVar(value='10'); tk.Entry(bar,textvariable=self.duration,width=5).pack(side='left')
        self.export_btn=tk.Button(bar,text='Xuất clip',command=self.export,bg='#00aeb8',fg='white',relief='flat',padx=16,pady=7); self.export_btn.pack(side='right',padx=4)
        coverbar=tk.Frame(self.root,bg='#1b1e23',padx=12,pady=6); coverbar.pack(fill='x')
        tk.Label(coverbar,text='Khi kéo chọn:',fg='white',bg='#1b1e23').pack(side='left',padx=(0,6))
        ttk.Combobox(coverbar,textvariable=self.selection_mode,state='readonly',width=18,values=['Bám theo người','Che & loại trừ']).pack(side='left')
        tk.Label(coverbar,text='Icon che:',fg='white',bg='#1b1e23').pack(side='left',padx=(16,6))
        ttk.Combobox(coverbar,textvariable=self.icon_choice,state='readonly',width=13,values=['Mặt cười','Ngôi sao','Tia chớp']).pack(side='left')
        tk.Button(coverbar,text='Xóa tất cả vùng che',command=self.clear_covers,bg='#343a40',fg='white',relief='flat',padx=9,pady=5).pack(side='left',padx=12)
        tk.Label(coverbar,text='Ở chế độ Che: khoanh trọn người cần loại. Icon che kín họ trong khung hình AI quét và video xuất.',fg='#aeb9c2',bg='#1b1e23',anchor='w').pack(side='left',fill='x',expand=True)
        percentbar=tk.Frame(self.root,bg='#202329',padx=12,pady=5); percentbar.pack(fill='x')
        tk.Checkbutton(percentbar,text='Hiện cột %',variable=self.show_percent,command=self.show_frame,bg='#202329',fg='white',selectcolor='#343a40',activebackground='#202329',activeforeground='white').pack(side='left')
        tk.Label(percentbar,text='Giá trị:',fg='white',bg='#202329').pack(side='left',padx=(10,5))
        percent_spin=tk.Spinbox(percentbar,from_=0,to=100,increment=1,textvariable=self.percent_value,width=5,justify='center'); percent_spin.pack(side='left')
        percent_spin.bind('<KeyRelease>',lambda e:self.show_frame()); percent_spin.bind('<<Increment>>',lambda e:self.show_frame())
        tk.Label(percentbar,text='Góc:',fg='white',bg='#202329').pack(side='left',padx=(12,5))
        percent_position=ttk.Combobox(percentbar,textvariable=self.percent_corner,state='readonly',width=13,values=['Trên trái','Trên phải','Dưới trái','Dưới phải']); percent_position.pack(side='left')
        percent_position.bind('<<ComboboxSelected>>',lambda e:self.show_frame())
        tk.Label(percentbar,text='Thanh hiển thị cố định trong góc video xuất.',fg='#aeb9c2',bg='#202329',anchor='w').pack(side='left',padx=12)
        bottom=tk.Frame(self.root,bg='#17191d',padx=10,pady=6); bottom.pack(side='bottom',fill='x')
        self.seek=tk.Scale(bottom,from_=0,to=100,orient='horizontal',showvalue=False,command=self.seek_to,bg='#17191d',fg='white',highlightthickness=0); self.seek.pack(fill='x')
        prog_row=tk.Frame(bottom,bg='#17191d'); prog_row.pack(fill='x',pady=(4,0))
        tk.Label(prog_row,textvariable=self.status,anchor='w',fg='#d8dce0',bg='#17191d').pack(side='left',fill='x',expand=True)
        self.progress_bar=tk.Canvas(prog_row,width=260,height=20,bg='#2a2f36',highlightthickness=1,highlightbackground='#3c424c'); self.progress_bar.pack(side='right',padx=(10,0))
        self.progress_bar.bind('<Configure>',lambda e:self._draw_progress(self.progress_pct))
        self._draw_progress(0.0)
        self.canvas=tk.Canvas(self.root,bg='#090a0c',highlightthickness=0,cursor='crosshair'); self.canvas.pack(fill='both',expand=True,padx=10,pady=(8,4))
        self.canvas.bind('<ButtonPress-1>',self.down); self.canvas.bind('<B1-Motion>',self.move); self.canvas.bind('<ButtonRelease-1>',self.up); self.canvas.bind('<Configure>',lambda e:self.show_frame())

    def choose(self):
        p=filedialog.askopenfilename(title='Chọn video',filetypes=[('Video','*.mp4 *.mov *.mkv *.avi'),('Tất cả','*.*')])
        if p:self.open_video(p)
    def open_video(self,p):
        if self.cap:self.cap.release()
        c=cv2.VideoCapture(p)
        if not c.isOpened(): messagebox.showerror(TITLE,'Không mở được video.'); return
        self.cap=c; self.path=p; self.fps=c.get(cv2.CAP_PROP_FPS) or 30; self.total=int(c.get(cv2.CAP_PROP_FRAME_COUNT)); self.pos=0; self.roi=None; self.cover_rois=[]
        self.seek.configure(to=max(1,self.total-1)); self.read_frame(0)
        self.status.set(f'{os.path.basename(p)}  |  {self.total/max(1,self.fps):.1f}s — kéo khoanh quanh học viên cần bám.')
    def read_frame(self,n):
        if not self.cap:return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,int(n)); ok,fr=self.cap.read()
        if ok:self.frame=fr; self.pos=int(n); self.show_frame()
    def seek_to(self,val):
        if self.cap and not self.busy and not self.playing:
            n=int(float(val))
            if abs(n-self.pos)>1:self.read_frame(n)
    def toggle_play(self):
        if not self.cap:return
        self.playing=not self.playing
        if self.playing:self._tick()
    def _tick(self):
        if not self.playing or not self.cap:return
        n=min(self.total-1,self.pos+max(1,round(self.fps/12)))
        if n>=self.total-1:self.playing=False;return
        self.read_frame(n); self.seek.set(n); self.root.after(40,self._tick)
    def show_frame(self):
        if self.frame is None:return
        h,w=self.frame.shape[:2]; cw=self.canvas.winfo_width(); ch=self.canvas.winfo_height()
        if cw<=1 or ch<=1:
            self.root.after(120,self.show_frame); return
        s=min(cw/w,ch/h); self.scale=s
        rw,rh=int(w*s),int(h*s); self.offset=((cw-rw)//2,(ch-rh)//2)
        preview=self.frame.copy()
        for item in self.cover_rois: preview=draw_icon_mask(preview,item['roi'],item['icon'])
        if self.show_percent.get():
            try: preview=draw_percent_column(preview,int(self.percent_value.get()),self.percent_corner.get())
            except (ValueError,tk.TclError): pass
        rgb=cv2.cvtColor(preview,cv2.COLOR_BGR2RGB); im=Image.fromarray(rgb).resize((rw,rh)); self.photo=ImageTk.PhotoImage(im)
        self.canvas.delete('all'); ox,oy=self.offset; self.canvas.create_image(ox,oy,image=self.photo,anchor='nw')
        if self.roi:
            x,y,bw,bh=self.roi; self.canvas.create_rectangle(ox+x*s,oy+y*s,ox+(x+bw)*s,oy+(y+bh)*s,outline='#00f0c8',width=3)
            self.canvas.create_text(ox+x*s,oy+y*s-8,text='Đối tượng',fill='#00f0c8',anchor='sw')
        for item in self.cover_rois:
            x,y,bw,bh=item['roi']; self.canvas.create_rectangle(ox+x*s,oy+y*s,ox+(x+bw)*s,oy+(y+bh)*s,outline='#ff4ac8',width=3)
            self.canvas.create_text(ox+x*s,oy+y*s-8,text='Loại khỏi AI',fill='#ff4ac8',anchor='sw')
    def down(self,e):
        self.drag=(e.x,e.y)
        if self.selection_mode.get()=='Bám theo người':self.roi=None
    def move(self,e):
        if self.drag:
            self.show_frame(); color='#00f0c8' if self.selection_mode.get()=='Bám theo người' else '#ff4ac8'; self.canvas.create_rectangle(*self.drag,e.x,e.y,outline=color,width=3)
    def up(self,e):
        if not self.drag or self.frame is None:return
        x0,y0=self.drag; self.drag=None; ox,oy=self.offset; s=self.scale; h,w=self.frame.shape[:2]
        x1=max(0,min(w-1,int((min(x0,e.x)-ox)/s))); y1=max(0,min(h-1,int((min(y0,e.y)-oy)/s)))
        x2=max(0,min(w,int((max(x0,e.x)-ox)/s))); y2=max(0,min(h,int((max(y0,e.y)-oy)/s)))
        if x2-x1>=8 and y2-y1>=8:
            selected=(x1,y1,x2-x1,y2-y1)
            if self.selection_mode.get()=='Che & loại trừ':
                if selected[2]*selected[3]>w*h*.65: messagebox.showinfo(TITLE,'Hãy khoanh sát quanh người cần che.');return
                if self.roi and overlap_fraction(selected,self.roi)>.5: messagebox.showinfo(TITLE,'Vùng che trùng với người đang được focus. Hãy khoanh người khác để loại trừ.');return
                self.cover_rois.append({'roi':selected,'icon':self.icon_choice.get()}); self.show_frame()
                self.status.set(f'Đã thêm vùng che #{len(self.cover_rois)}; người này sẽ bị phủ icon trong AI scan và clip xuất.')
            else:
                self.roi=selected; self.show_frame(); self.status.set('Đã chọn người cần focus. Chuyển sang “Che & loại trừ” để bỏ các người dễ gây nhầm.')
    def clear_roi(self): self.roi=None; self.show_frame(); self.status.set('Kéo chuột khoanh quanh học viên cần bám.')
    def clear_covers(self): self.cover_rois=[]; self.show_frame(); self.status.set('Đã xóa các vùng che.')
    def output_size(self,fw,fh):
        a=self.aspect.get()
        ratio={'Dọc 9:16':9/16,'Vuông 1:1':1,'Ngang 16:9':16/9}[a]
        if fw/fh >= ratio:
            baseh=fh; basew=min(fw,int(fh*ratio))
        else:
            basew=fw; baseh=min(fh,int(fw/ratio))
        return max(2,basew//2*2),max(2,baseh//2*2)
    def _draw_progress(self, pct):
        c=getattr(self,'progress_bar',None)
        if not c:return
        pct=max(0.0,min(100.0,float(pct))); w=max(2,c.winfo_width() or 260); h=max(2,c.winfo_height() or 20)
        c.delete('all'); fw=int(round(w*pct/100.0))
        if fw>0:c.create_rectangle(0,0,fw,h,fill='#00aeb8',outline='')
        txt=f'{pct:.1f}%' if (self.busy or pct>=100.0) else 'Sẵn sàng'
        c.create_text(w//2,h//2,text=txt,fill='white',font=('Segoe UI',9,'bold'))
    def export(self):
        if self.busy: return
        if not self.path or not self.roi: messagebox.showinfo(TITLE,'Mở video rồi kéo khoanh chọn một người trước khi xuất.');return
        if self.frame is not None:
            fh,fw=self.frame.shape[:2]; _,_,rw,rh=self.roi
            if rw*rh>fw*fh*.55: messagebox.showinfo(TITLE,'Vùng chọn đang quá lớn. Hãy khoanh sát quanh một học viên rồi xuất lại.');return
        try: secs=max(.5,min(float(self.duration.get()),600))
        except ValueError: messagebox.showerror(TITLE,'Thời lượng cần là số giây.');return
        try: percentage=max(0,min(100,int(self.percent_value.get())))
        except (ValueError,tk.TclError): messagebox.showerror(TITLE,'Phần trăm phải là số nguyên từ 0 đến 100.');return
        save_dir=self.save_dir or os.path.dirname(self.path) or '.'
        suggested=next_output_name(save_dir,self.save_base,'.mp4')
        p=filedialog.asksaveasfilename(title='Lưu video tracking',initialdir=save_dir,initialfile=suggested,defaultextension='.mp4',filetypes=[('MP4','*.mp4')])
        if not p:return
        self.save_dir=os.path.dirname(p) or save_dir
        chosen_stem=os.path.splitext(os.path.basename(p))[0]
        m=re.match(r'^(.*?)(\d+)$',chosen_stem)
        self.save_base=(m.group(1) if (m and m.group(1)) else chosen_stem) or 'tracking'
        self.playing=False; start=self.pos; roi=self.roi; covers=[dict(item) for item in self.cover_rois]; show_percent=self.show_percent.get(); percent_corner=self.percent_corner.get()
        self.busy=True; self.cancel_flag=False; self.worker_done=''; self.progress_msg=''; self.progress_pct=0.0
        self._draw_progress(0.0)
        self.export_btn.configure(text='Hủy xuất (0%)',bg='#d9534f',command=self.cancel_export)
        self.status.set(f'Đang chuẩn bị xuất {secs:g}s (từ vị trí hiện tại)…')
        threading.Thread(target=self._render,args=(p,start,roi,secs,covers,show_percent,percentage,percent_corner),daemon=True).start()
        self.root.after(300,self._poll)
    def cancel_export(self):
        if self.busy:
            self.cancel_flag=True; self.progress_msg='Đang hủy xuất video…'
    def on_close(self):
        self.playing=False; self.cancel_flag=True
        if self.cap:
            try:self.cap.release()
            except:pass
            self.cap=None
        self.root.destroy()
    def _poll(self):
        if self.worker_done:
            pct_done=100.0 if self.worker_done.startswith('Xuất xong:') else 0.0
            self.busy=False; self.progress_pct=pct_done; self._draw_progress(pct_done)
            self.export_btn.configure(text='Xuất clip',bg='#00aeb8',command=self.export)
            self.status.set(self.worker_done); self.worker_done=''; self.progress_msg=''; return
        self._draw_progress(self.progress_pct)
        self.export_btn.configure(text=f'Hủy xuất ({self.progress_pct:.0f}%)')
        if self.progress_msg: self.status.set(self.progress_msg)
        self.root.after(300,self._poll)
    def _render(self,out,start,roi,secs,cover_rois=None,show_percent=False,percentage=75,percent_corner='Trên phải'):
        proc=None; temp=None; cap=None
        try:
            cover_rois=cover_rois or []
            cap=cv2.VideoCapture(self.path); fps=cap.get(cv2.CAP_PROP_FPS) or 30; fw=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); fh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            ow,oh=self.output_size(fw,fh); nframes=min(int(secs*fps),max(1,self.total-start))
            x,y,bw,bh=roi; tracker=create_cv_tracker(); cap.set(cv2.CAP_PROP_POS_FRAMES,start); ok,first=cap.read()
            if not ok:raise RuntimeError('Không đọc được khung hình đã chọn.')
            tracker.init(first,tuple(int(v) for v in roi)); smooth=self.smooth.get(); cx=x+bw/2; cy=y+bh/2; alpha=1-smooth
            cover_tracks=[]
            for item in cover_rois:
                cover_tracker=create_cv_tracker(); cover_box=tuple(int(v) for v in item['roi']); cover_tracker.init(first,cover_box)
                cover_tracks.append({'tracker':cover_tracker,'box':cover_box,'icon':item['icon']})
            appearance=color_signature(first,roi); target_id=None; ai_model=None; ai_device='cpu'; ai_note='OpenCV CSRT dự phòng (chưa cài AI)'
            detect_interval=3
            try:
                import torch
                from ultralytics import YOLO
                self.progress_msg='Đang nạp model AI YOLO11n…'
                ai_device=0 if torch.cuda.is_available() else 'cpu'
                ai_model=YOLO('yolo11n.pt')
                ai_note='YOLO11n + BoT-SORT '+('(RTX GPU)' if ai_device==0 else '(CPU)')
                detect_interval=1 if ai_device==0 else max(3,round(fps/10))
            except Exception:
                ai_model=None
            try:
                import imageio_ffmpeg
                ff=imageio_ffmpeg.get_ffmpeg_exe()
            except Exception: ff='ffmpeg'
            fd,temp=tempfile.mkstemp(prefix='motiontrack_',suffix='.mp4'); os.close(fd)
            cmd=[ff,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{ow}x{oh}','-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-preset','ultrafast','-crf','19','-movflags','+faststart',temp]
            popen_opts={'stdin':subprocess.PIPE,'stderr':subprocess.PIPE}
            if os.name=='nt': popen_opts['creationflags']=getattr(subprocess,'CREATE_NO_WINDOW',0x08000000)
            proc=subprocess.Popen(cmd,**popen_opts)
            frame=first; t0=time.monotonic(); cancelled=False
            for i in range(nframes):
                if self.cancel_flag:
                    cancelled=True; break
                if i:
                    ok,frame=cap.read()
                    if not ok:break
                # Track excluded people separately, then put their opaque stickers on
                # the analysis frame before YOLO sees it.
                active_cover_boxes=[]
                for cover in cover_tracks:
                    if i:
                        try:
                            cover_good,cover_box=cover['tracker'].update(frame)
                            if cover_good:cover['box']=safe_box(cover_box,fw,fh)
                        except Exception:pass
                    active_cover_boxes.append(cover['box'])
                scan_frame=frame.copy()
                for cover in cover_tracks:scan_frame=draw_icon_mask(scan_frame,cover['box'],cover['icon'])
                # Keep a local tracker running every frame for brief detector misses.
                cv_good,cv_box=tracker.update(frame) if i else (True,roi)
                chosen=None
                if ai_model is not None and i%detect_interval==0:
                    try:
                        results=ai_model.track(scan_frame,persist=True,tracker='botsort.yaml',classes=[0],imgsz=960 if ai_device==0 else 640,conf=.12,device=ai_device,verbose=False)
                        dets=[]
                        if results and results[0].boxes is not None:
                            boxes=results[0].boxes
                            xyxy=boxes.xyxy.cpu().numpy(); ids=boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1]*len(xyxy)
                            for b,tid in zip(xyxy,ids):
                                xx,yy,xx2,yy2=b; tid=int(tid); candidate=(xx,yy,xx2-xx,yy2-yy)
                                if not overlaps_mask(candidate,active_cover_boxes):dets.append((tid if tid>=0 else None,candidate))
                        # Keep the current persistent ID whenever it is present.
                        if target_id is not None:
                            chosen=next((b for tid,b in dets if tid==target_id),None)
                        if chosen is None and dets:
                            prior=(cx,cy); best_score=-1; best=None
                            for tid,b in dets:
                                bx,by,bw0,bh0=b; mx=bx+bw0/2; my=by+bh0/2
                                dist=math.hypot(mx-prior[0],my-prior[1]); radius=max(220,math.hypot(bw0,bh0)*4)
                                motion=max(0.0,1.0-dist/radius)
                                app=hist_similarity(appearance,color_signature(frame,b))
                                overlap=0.0
                                if cv_good:
                                    ix,iy,iw,ih=cv_box; inter=max(0,min(ix+iw,bx+bw0)-max(ix,bx))*max(0,min(iy+ih,by+bh0)-max(iy,by))
                                    overlap=inter/max(1,iw*ih+bw0*bh0-inter)
                                if i==0 and target_id is None:
                                    rx,ry,rw,rh=roi; inter0=max(0,min(rx+rw,bx+bw0)-max(rx,bx))*max(0,min(ry+rh,by+bh0)-max(ry,by))
                                    roi_match=inter0/max(1,rw*rh)
                                    if bx<=rx+rw/2<=bx+bw0 and by<=ry+rh/2<=by+bh0:roi_match=max(roi_match,.85)
                                    score=.70*roi_match+.15*app+.15*motion
                                else:score=.48*motion+.42*app+.10*overlap
                                if score>best_score:best_score=score; best=(tid,b)
                            if best and best_score>=.20:
                                target_id,best_box=best; chosen=best_box
                        if chosen is not None:
                            chosen=safe_box(chosen,fw,fh)
                            # Re-anchor the local tracker occasionally to recover quickly after blur/occlusion.
                            if isinstance(tracker,OpticalFlowBoxTracker) or (i%8==0 and i>0):
                                tracker=create_cv_tracker(); tracker.init(frame,chosen)
                        elif cv_good:
                            chosen=safe_box(cv_box,fw,fh)
                    except Exception:
                        ai_model=None; ai_note='OpenCV tracker (AI bị lỗi khi infer)'
                elif ai_model is not None:
                    if cv_good: chosen=safe_box(cv_box,fw,fh)
                elif cv_good:
                    chosen=safe_box(cv_box,fw,fh)
                if chosen:
                    tx,ty,tw,th=chosen; txc=tx+tw/2; tyc=ty+th/2
                    dx=txc-cx; dy=tyc-cy; jump=math.hypot(dx,dy)/max(1,math.hypot(ow/self.zoom.get(),oh/self.zoom.get()))
                    gain=max(alpha,min(.62,jump*.30)); cx+=max(-fw*.055,min(fw*.055,dx*gain)); cy+=max(-fh*.055,min(fh*.055,dy*gain))
                # crop follows selected subject; crop dimensions set by requested aspect/zoom
                cropw=min(fw,max(2,int(ow/self.zoom.get()))); croph=min(fh,max(2,int(oh/self.zoom.get())))
                if cropw/croph > ow/oh:cropw=int(croph*ow/oh)
                else:croph=int(cropw*oh/ow)
                left=max(0,min(fw-cropw,int(cx-cropw/2))); top=max(0,min(fh-croph,int(cy-croph/2)))
                output_frame=frame.copy()
                for cover in cover_tracks:output_frame=draw_icon_mask(output_frame,cover['box'],cover['icon'])
                crop=output_frame[top:top+croph,left:left+cropw]
                rendered=cv2.resize(crop,(ow,oh),interpolation=cv2.INTER_AREA)
                if show_percent:rendered=draw_percent_column(rendered,percentage,percent_corner)
                proc.stdin.write(rendered.tobytes())
                if i==0 or (i+1)%2==0 or i+1==nframes:
                    done=i+1; elapsed=max(.001,time.monotonic()-t0); eta=int(elapsed/done*(nframes-done)); pct=done*100.0/max(1,nframes)
                    eta_txt=f'{eta//60}p{eta%60:02d}s' if eta>=60 else f'{eta}s'
                    self.progress_pct=pct
                    self.progress_msg=f'Đang xuất: {done}/{nframes} khung ({pct:.1f}%) | còn ~{eta_txt}…'
            if cancelled:
                try: proc.stdin.close()
                except: pass
                if proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(timeout=5)
                    except Exception: proc.kill(); proc.wait()
                self.worker_done='Đã hủy xuất video.'
                return
            proc.stdin.close(); err=proc.stderr.read().decode('utf-8','replace'); code=proc.wait()
            if code:raise RuntimeError(err[-500:] or 'FFmpeg xuất video lỗi.')
            self.progress_pct=99.0; self.progress_msg='Đang ghép âm thanh và hoàn tất file MP4…'
            # Restore original audio from the same start position, when the source has audio.
            mux=[ff,'-y','-loglevel','error','-i',temp,'-ss',f'{start/fps:.4f}','-i',self.path,'-map','0:v:0','-map','1:a:0?','-c:v','copy','-c:a','aac','-movflags','+faststart','-shortest',out]
            m=subprocess.run(mux,capture_output=True,text=True)
            if m.returncode:shutil.move(temp,out)
            else:os.remove(temp)
            self.progress_pct=100.0
            self.worker_done='Xuất xong: '+out+' | '+ai_note+f' | đã loại {len(cover_tracks)} vùng khỏi AI'
        except Exception as e:
            if proc and proc.poll() is None:proc.kill()
            self.worker_done='Lỗi xuất video: '+str(e)
        finally:
            if cap is not None:
                try:cap.release()
                except:pass
            if temp and os.path.exists(temp):
                try:os.remove(temp)
                except:pass

def main():
    root=tk.Tk(); src=sys.argv[1] if len(sys.argv)>1 else None; app=MotionTrackApp(root,src); app.worker_done=''; root.mainloop()
if __name__=='__main__':main()
