"""2부 배경 2장, 새 몬스터 8종, 새 보스 그림을 기존 그림에서 만들어 낸다. 실행: python3 tools/make_part2.py"""
import os, math, numpy as np, cv2, cairocffi as cairo
from PIL import Image
from make_armor import ART, rgb, grad, HERO
def load(n):return np.array(Image.open(f'{ART}/{n}.webp').convert('RGBA')).astype(np.float32)/255
def out(a,n,q=88):Image.fromarray((np.clip(a,0,1)*255+.5).astype(np.uint8)).save(f'{ART}/{n}.webp',quality=q,method=6)
rng=np.random.default_rng(3)
def scene_frost():
    a=load('volcano')[:,::-1,:3];h,w=a.shape[:2]
    b=a[...,::-1].copy()                                   # 주황 용암 → 푸른 얼음 폭포
    hsv=cv2.cvtColor(b,cv2.COLOR_RGB2HSV);hsv[...,1]*=.72;hsv[...,2]=hsv[...,2]**.78;b=cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
    y=np.linspace(0,1,h)[:,None,None];x=np.linspace(0,1,w)[None,:,None]
    lum=b.mean(-1,keepdims=True)
    ice=grad(np.clip(b.mean(-1)*1.05,0,1),'#132449 #5f8fd0 #eaf7ff');b=b*.38+ice*.62
    # 하늘의 오로라
    sky=np.clip(1-y/.42,0,1)*np.clip(1.25-lum*.9,0,1)
    band=np.exp(-((y-.17-.05*np.sin(x*7)-.03*np.sin(x*17))/.075)**2)*(.6+.4*np.sin(x*46)**2)
    b=b+(rgb('#7dffd6')*band*.42+rgb('#c79bff')*np.exp(-((y-.07-.04*np.sin(x*5+1))/.06)**2)*.35)*sky
    # 위를 향한 면에 눈을 쌓는다
    g=cv2.GaussianBlur(lum[...,0],(0,0),1.6);gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
    snow=np.clip(gy*3.2,0,1)*((y[...,0]>.18)&(y[...,0]<.64));snow=cv2.GaussianBlur(snow.astype(np.float32),(0,0),.8)[...,None]
    b=b*(1-snow*.8)+rgb('#f2f9ff')*snow*.8
    # 바닥: 눈 덮인 얼음판
    f=np.clip((y-.625)/.03,0,1);n=cv2.resize(rng.random((22,9)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)[...,None]
    n2=cv2.resize(rng.random((70,26)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)[...,None]
    cover=np.clip((n*.7+n2*.3-.36)*2.1,0,1);ground=lum*rgb('#8fb7e6')*1.55+rgb('#1c3358')*.35
    ground=ground*(1-cover*.62)+(rgb('#dcecff')*(.80+.14*n2))*cover*.62
    b=b*(1-f)+ground*f;out(b,'frost')
def scene_faded():
    a=load('village')[:,::-1,:3];h,w=a.shape[:2];y=np.linspace(0,1,h)[:,None,None];x=np.linspace(0,1,w)[None,:,None]
    lum=(a@np.array([.3,.55,.15],np.float32))
    warm=np.clip((a[...,0]-a[...,2]-.45)*2.2,0,1)*np.clip((lum-.5)*3,0,1)
    b=grad(np.clip(lum*1.02-warm*.45,0,1),'#1d1a33 #7c7aa0 #dcdcf0')
    fog=cv2.GaussianBlur(cv2.resize(rng.random((9,14)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC),(0,0),14)[...,None]
    amt=np.clip(fog*1.1-.22,0,1)*np.exp(-((y-.52)/.2)**2)*.95
    b=b*(1-amt)+rgb('#c9c6e6')*amt
    st=np.zeros((h,w),np.float32)
    for _ in range(60):cv2.circle(st,(int(rng.integers(0,w)),int(rng.integers(0,h*.55))),int(rng.integers(0,2)),float(rng.uniform(.3,.9)),-1,cv2.LINE_AA)
    st=np.maximum(st,cv2.GaussianBlur(st,(0,0),2)*1.5)[...,None];b=b+rgb('#b8a4ff')*st*.6
    b*=1-.18*np.abs(x-.5)*2;out(b,'faded')
def ramp(n,pal,new,sat_keep=0,eyes=None):
    a=load(n);c=a[...,:3];l=c@np.array([.3,.55,.15],np.float32);m=a[...,3]>.5
    lo,hi=np.percentile(l[m],[2,98]);l=np.clip((l-lo)/(hi-lo),0,1);o=grad(l,pal)
    s=c.max(-1)-c.min(-1);k=np.clip((s-sat_keep)*4,0,1)[...,None] if sat_keep else 0
    o=o*(1-k)+c*k
    out(np.dstack([o,a[...,3]]),new)
def boss_wolf():
    a=Image.open(f'{ART}/wolf.webp').convert('RGBA');W,H=512,360;pad=70
    a=np.array(a.resize((W,H),Image.LANCZOS)).astype(np.float32)/255;c=a[...,:3]
    hs=cv2.cvtColor(c,cv2.COLOR_RGB2HSV);eye=((hs[...,0]>35)&(hs[...,0]<65)&(hs[...,1]>.5)).astype(np.float32);eye=cv2.GaussianBlur(eye,(0,0),1)[...,None]
    l=c@np.array([.3,.55,.15],np.float32);m=a[...,3]>.5;lo,hi=np.percentile(l[m],[2,98]);l=np.clip((l-lo)/(hi-lo),0,1)
    o=grad(l,'#152a55 #6fa4e4 #f7fdff')*(1-eye)+rgb('#ffe27a')*eye
    sf=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H+pad);x=cairo.Context(sf);x.set_line_join(cairo.LINE_JOIN_ROUND)
    def shard(bx,by,ang,L,wd):
        ux,uy=math.cos(ang),math.sin(ang);nx,ny=-uy,ux;p=[(bx+nx*wd,by+ny*wd),(bx+ux*L*.7+nx*wd*.8,by+uy*L*.7+ny*wd*.8),(bx+ux*L,by+uy*L),(bx+ux*L*.66-nx*wd*.7,by+uy*L*.66-ny*wd*.7),(bx-nx*wd,by-ny*wd)]
        x.move_to(*p[0]);[x.line_to(*q) for q in p[1:]];x.close_path()
        g=cairo.LinearGradient(bx,by,bx+ux*L,by+uy*L);g.add_color_stop_rgb(0,*rgb('#4c8fe0'));g.add_color_stop_rgb(.6,*rgb('#a6e6ff'));g.add_color_stop_rgb(1,1,1,1)
        x.set_source(g);x.fill_preserve();x.set_source_rgb(*rgb('#17305e'));x.set_line_width(3);x.stroke()
        x.move_to(bx,by);x.line_to(*p[2]);x.line_to(*p[1]);x.line_to(*p[0]);x.close_path();x.set_source_rgba(1,1,1,.38);x.fill()
    for bx,by,d,L,wd in [(150,150,-112,54,10),(190,128,-104,74,12),(232,104,-108,92,14),(276,78,-112,88,13),(316,58,-120,66,11),(120,166,-128,40,8)]:shard(bx,by+pad,math.radians(d),L,wd)
    back=np.ndarray((H+pad,W,4),np.uint8,sf.get_data()).copy().astype(np.float32)/255
    sf=cairo.ImageSurface(cairo.FORMAT_ARGB32,W,H+pad);x=cairo.Context(sf);x.set_line_join(cairo.LINE_JOIN_ROUND)
    for i,(d,L) in enumerate([(-128,34),(-108,48),(-88,58),(-68,46),(-48,30)]):shard(394+i*14,44+pad+i*7,math.radians(d),L,7)
    crown=np.ndarray((H+pad,W,4),np.uint8,sf.get_data()).copy().astype(np.float32)/255
    base=np.zeros((H+pad,W,4),np.float32);base[pad:,:,:3]=o*a[...,3:4];base[pad:,:,3]=a[...,3]
    def over(f,b):return f+b*(1-f[...,3:4])
    fx=lambda q:q[...,[2,1,0,3]]
    r=over(fx(crown),over(base,fx(back)));r[...,:3]/=np.maximum(r[...,3:4],1e-4);out(r,'wolfking',90)
def shades():
    EYE={'hero':[(.752,.125),(.80,.128)],'hero-yunho':[(.758,.128),(.80,.128)],'hero-seorin':[(.755,.142),(.80,.145)],'hero-haeun':[(.722,.122),(.775,.125)]}
    for n in HERO:
        a=load(n);h,w=a.shape[:2];c=a[...,:3];l=c@np.array([.3,.55,.15],np.float32)
        o=grad(np.clip(l*.95,0,1),'#0c0818 #3a2f66 #b9b0ea')
        al=a[...,3].copy();y=np.linspace(0,1,h)[:,None];x=np.linspace(0,1,w)[None,:]
        # 망토와 발끝이 안개로 흩어진다
        nz=cv2.resize(rng.random((40,30)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
        fade=np.clip((.40-x)*3,0,1)*np.clip((y-.45)*2.6,0,1);al*=np.clip(1-np.clip(fade*1.6-nz*.8,0,1),0,1)
        gl=np.zeros((h,w),np.float32)
        for ex,ey in EYE[n]:cv2.ellipse(gl,(int(ex*w),int(ey*h)),(4,1),12,0,360,1,-1,cv2.LINE_AA)
        gl=np.clip(gl+cv2.GaussianBlur(gl,(0,0),3)*1.6,0,1)[...,None]*(a[...,3:4]>.5);o=o*(1-gl)+rgb('#ff8fb8')*gl+gl**3*.4
        ed=cv2.GaussianBlur(a[...,3],(0,0),2.2);rim=np.clip((1-ed)*1.5,0,1)[...,None]*.7;o=o*(1-rim)+rgb('#a48bff')*rim
        out(np.dstack([np.clip(o,0,1),al]),n+'-shade')
if __name__=='__main__':
    scene_frost();scene_faded();boss_wolf();shades()
    ice='#16305c #6fb0e8 #f6fdff';fade='#17132b #6a6590 #dedcf2'
    ramp('wolf',ice,'icewolf',.42);ramp('golem',ice,'icegolem');ramp('bat','#1b2f63 #7fb6f2 #ffffff','icebat');ramp('archer','#1d2b52 #7aa2d8 #f4fbff','icearcher',.62)
    ramp('skel',fade,'fadeskel');ramp('mage',fade,'fademage');ramp('orc',fade,'fadeorc');ramp('mush',fade,'fademush')
