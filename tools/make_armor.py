"""영웅 원본 그림에서 갑옷 3단계(-t1, -t2, -t3) 그림을 만든다.
원본의 철판·장식·천을 구분해 불투명한 새 색으로 바꾸고, 어깨 장식과 보석을 그려 넣는다.
실행: python3 tools/make_armor.py   (필요: pillow numpy opencv-python cairocffi)"""
import os, math, numpy as np, cv2, cairocffi as cairo
from PIL import Image
ART=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','art')
def rgb(h):h=h.lstrip('#');return np.array([int(h[i:i+2],16) for i in(0,2,4)],np.float32)/255
HERO={
 'hero':dict(head=[[(.50,0),(.93,0),(.93,.17),(.82,.216),(.755,.236),(.70,.215),(.665,.192),(.62,.176),(.52,.168)]],skin=[],
  cloth=[(338,360),(0,14),(205,232)],csat=.42,sh=(.545,.235),far=(.862,.262),gem=(.835,.452),knee=[(.605,.68),(.845,.675)],chest=(.775,.30),
  pal={1:('#33211b #8f6444 #e9c39a','#2c3038 #7d8794 #dfe6ec','#122a20 #3f7a56 #9fd6a4'),
       2:('#33406e #a4bbe6 #ffffff','#6b4a17 #e2b248 #fff3bd','#101f55 #3465cf #9cc9ff'),
       3:('#5a3312 #e2a93c #fff6c4','#7b5a2a #f7e3a0 #ffffff','#6d6a86 #e9e6f5 #ffffff')}),
 'hero-yunho':dict(head=[[(.48,0),(.92,0),(.92,.17),(.83,.216),(.77,.222),(.71,.20),(.665,.185),(.55,.186),(.5,.17)]],skin=[],
  cloth=[(345,360),(0,34)],csat=.60,sh=(.50,.262),far=(.835,.255),gem=(.82,.445),knee=[(.60,.70),(.845,.71)],chest=(.79,.315),
  pal={1:('#2a2f38 #6f7c8c #d5dee6','#4a2e1c #a06f43 #ecc596','#172239 #41608f #a9c6e6'),
       2:('#4a3350 #c9b3c4 #ffffff','#6e3a12 #ea9a3c #ffeab0','#5a0f1c #d2334a #ffa28f'),
       3:('#150d14 #4a2f36 #c98f7d','#7a3a0a #ffbf3c #fffbd0','#8a1a08 #ff7a1e #ffe98a')}),
 'hero-seorin':dict(head=[[(.30,0),(.91,0),(.89,.19),(.82,.245),(.70,.235),(.66,.225),(.585,.222),(.545,.225),(.52,.25),(.49,.30),(.42,.35),(.14,.352),(.14,.18)]],skin=[[(.66,.21),(.84,.21),(.84,.30),(.70,.30)]],
  cloth=[(155,200)],csat=.30,sh=(.545,.265),far=(.862,.262),gem=(.795,.438),knee=[(.61,.665),(.815,.655)],chest=(.765,.31),
  pal={1:('#33281f #8d7558 #ead6b4','#2f3a44 #7f93a1 #e2edf2','#3a2417 #93633f #e0b488'),
       2:('#2f5270 #a9d3e8 #ffffff','#5a5a78 #cfd6f0 #ffffff','#0e2a63 #2c74d6 #9be2ff'),
       3:('#3a6f86 #c8f3f4 #ffffff','#7a5a18 #f3cb5a #fffbd2','#0a4f66 #21c3cf #d5fff6')}),
 'hero-haeun':dict(head=[[(.44,0),(.88,0),(.88,.15),(.80,.206),(.735,.212),(.66,.20),(.60,.196),(.46,.19)]],
  skin=[[(.52,.27),(.67,.27),(.67,.37),(.54,.36)],[(.58,.49),(.86,.49),(.86,.63),(.58,.63)],[(.66,.19),(.80,.19),(.80,.285),(.68,.29)]],
  cloth=[(262,300)],csat=.30,cval=.42,sh=(.525,.245),far=(.845,.252),gem=(.815,.435),knee=[(.605,.66),(.83,.66)],chest=(.755,.30),
  pal={1:('#33231f #7c5a50 #dcbca8','#30343f #858c9c #e4e8f0','#3a0f22 #8f3350 #e29aae'),
       2:('#3b3a6b #b7b9e8 #ffffff','#6a5a86 #dccdf6 #ffffff','#241056 #5b3fd0 #c3b2ff'),
       3:('#120e26 #3c3468 #a99ae6','#80601c #f6d264 #fffcd8','#0d0a33 #3a2a92 #b58cff')})}
# 팔과 몸통 사이로 보이는 망토 안쪽, 팔 영역(망토에서 제외)
BACK={'hero':[(.55,.355),(.66,.37),(.635,.415),(.59,.47),(.58,.53),(.5,.67),(.42,.71),(.42,.355)],
 'hero-yunho':[(.54,.365),(.635,.375),(.63,.415),(.60,.45),(.575,.50),(.53,.62),(.44,.68),(.40,.68),(.40,.365)],
 'hero-seorin':[(.40,.36),(.52,.36),(.52,.62),(.47,.72),(.36,.72),(.36,.36)],
 'hero-haeun':[(.545,.355),(.655,.36),(.645,.40),(.60,.45),(.585,.50),(.59,.57),(.535,.66),(.50,.73),(.36,.73),(.36,.355)]}
ARM={'hero':[.47,.296,.55,.294,.579,.332,.573,.399,.526,.458,.54,.535,.575,.565,.52,.605,.455,.585,.447,.484,.452,.403],
 'hero-yunho':[.475,.307,.56,.304,.576,.34,.564,.405,.544,.465,.565,.558,.519,.6,.455,.575,.451,.505,.455,.423],
 'hero-seorin':[.524,.327,.603,.326,.617,.364,.583,.413,.56,.467,.59,.554,.57,.6,.51,.6,.485,.56,.497,.47,.497,.4],
 'hero-haeun':[.52,.30,.605,.317,.615,.35,.587,.407,.568,.46,.60,.541,.58,.59,.525,.592,.483,.553,.485,.474,.494,.399]}
ONLY={'hero-haeun':[[(.44,.205),(.72,.215),(.81,.255),(.70,.272),(.62,.30),(.52,.36),(.40,.42),(.40,.3)],[(.765,.475),(.885,.475),(.87,.61),(.77,.59)]],
 'hero-seorin':[[(.40,.22),(.98,.22),(.98,.685),(.40,.685)]]}
GLOW={'hero':'#ffe27a','hero-yunho':'#ff9a3c','hero-seorin':'#6ff3ff','hero-haeun':'#d3a4ff'}
def poly(shape,pts):
    m=np.zeros(shape,np.uint8);h,w=shape
    cv2.fillPoly(m,[np.array([(x*w,y*h) for x,y in pts],np.int32)],255,cv2.LINE_AA);return m.astype(np.float32)/255
def grad(l,pal):
    a,b,c=[rgb(x) for x in pal.split()];l=l[...,None];return np.where(l<.5,a+(b-a)*l*2,b+(c-b)*(l*2-1))
def norm(v,m):
    s=v[m>.5]
    if s.size<50:return v
    lo,hi=np.percentile(s,[3,97]);return np.clip((v-lo)/(hi-lo+1e-6),0,1)
def make(name,tier):
    c=HERO[name];src=np.array(Image.open(f'{ART}/{name}.webp').convert('RGBA')).astype(np.float32)/255
    col,al=src[...,:3],src[...,3];h,w=al.shape
    hsv=cv2.cvtColor(col,cv2.COLOR_RGB2HSV);H,S,V=hsv[...,0],hsv[...,1],hsv[...,2]
    keep=np.zeros((h,w),np.float32)
    for p in c['head']:keep=np.maximum(keep,poly((h,w),p))
    for p in c['skin']:
        sk=((H>8)&(H<33)&(S>.26)&(S<.78)&(V>.38)).astype(np.float32)
        sk=cv2.morphologyEx(sk,cv2.MORPH_OPEN,np.ones((3,3)));sk=cv2.morphologyEx(sk,cv2.MORPH_CLOSE,np.ones((5,5)))
        keep=np.maximum(keep,poly((h,w),p)*sk)
    cloth=np.zeros((h,w),bool)
    for a,b in c['cloth']:cloth|=(H>=a)&(H<=b)
    cloth&=(S>c['csat'])
    capeZone=(np.arange(w)[None,:]/w<np.interp(np.arange(h)/h,[0,.3,.4,.6,1],[.5,.5,.44,.46,.46])[:,None])
    cloth|=capeZone&(np.arange(h)[:,None]/h>.33)&(np.arange(h)[:,None]/h<.82)&~((H>22)&(H<62)&(V>.62)&(S<.62))
    if 'cval' in c:cloth&=(V>c['cval'])|capeZone
    if name in ONLY:cloth&=capeZone|(sum(poly((h,w),p) for p in ONLY[name])>.5)
    gold=(H>20)&(H<62)&(V>.55)&(S<.62)
    a=ARM[name];arm=poly((h,w),list(zip(a[::2],a[1::2])))>.5
    cloth=(cloth&~(arm&(np.arange(h)[:,None]/h>.36)))|((poly((h,w),BACK[name])>.5)&~arm&~gold)
    n,lab,st,_=cv2.connectedComponentsWithStats(cloth.astype(np.uint8));cloth=np.isin(lab,[i for i in range(1,n) if st[i,4]>60])
    trim=(H>18)&(H<66)&(S>.13)&(S<.66)&(V>.42)&~cloth
    if name=='hero-yunho':trim=(H>22)&(H<50)&(S>.18)&(V>.46)&~((H<34)&(S>.68))&~(cloth&~capeZone&(S>.7));cloth&=~trim
    dark=(V<.27)&~cloth&~trim
    metal=~cloth&~trim&~dark
    masks=[cv2.GaussianBlur(cv2.medianBlur(m.astype(np.uint8)*255,3).astype(np.float32)/255,(0,0),.55) for m in(metal,trim,cloth,dark)]
    tot=sum(masks)+1e-6
    P=c['pal'][tier];lum=V*.75+col.mean(-1)*.25
    body=(al>.5)&(keep<.5)
    base=[grad(norm(lum,metal&body)**.92,P[0]),grad(norm(lum,trim&body),P[1]),grad(norm(lum,cloth&body),P[2]),
          (.55*col+.45*grad(np.clip(lum*2.2,0,1)*.55,P[0]))]
    out=sum(b*(m/tot)[...,None] for b,m in zip(base,masks))
    out=out*(1-keep[...,None])+col*keep[...,None]
    # 전설 망토: 별 무늬
    if tier==3:
        rng=np.random.default_rng(7);st=np.zeros((h,w),np.float32)
        ys,xs=np.where((masks[2]>.9)&capeZone&(al>.9))
        for i in rng.choice(len(ys),46,replace=False):cv2.circle(st,(int(xs[i]),int(ys[i])),int(rng.integers(0,2)),float(rng.uniform(.5,1)),-1,cv2.LINE_AA)
        g=rgb(GLOW[name] if name!='hero' else '#f2b93a');st=np.maximum(st,cv2.GaussianBlur(st,(0,0),1.6)*1.2)[...,None]
        out=out*(1-np.clip(st,0,1))+g*np.clip(st,0,1)
    img=np.dstack([np.clip(out,0,1),al])
    if tier>1:img=ornaments(img,name,c,tier,P)
    Image.fromarray((img*255+.5).astype(np.uint8)).save(f'{ART}/{name}-t{tier}.webp',quality=90,method=6)
def ornaments(img,name,c,tier,P):
    h,w=img.shape[:2];SS=1
    sf=cairo.ImageSurface(cairo.FORMAT_ARGB32,w,h);x=cairo.Context(sf);x.set_line_join(cairo.LINE_JOIN_ROUND)
    m=[rgb(v) for v in P[0].split()];t=[rgb(v) for v in P[1].split()];g=rgb(GLOW[name]);ink=(.12,.08,.16)
    def shape(pts,c0,c1,edge,lw=1.1):
        # 끝이 뾰족한 깃 모양 (밑동, 배, 끝, 등)
        (bx,by),(px,py),(tx,ty),(qx,qy)=pts
        x.move_to(bx,by);x.curve_to(px,py,px,py,tx,ty);x.curve_to(qx,qy,qx,qy,bx,by);x.close_path()
        gr=cairo.LinearGradient(bx,by,tx,ty);gr.add_color_stop_rgb(0,*c0);gr.add_color_stop_rgb(1,*c1)
        x.set_source(gr);x.fill_preserve();x.set_source_rgb(*ink);x.set_line_width(lw+1);x.stroke_preserve();x.set_source_rgb(*edge);x.set_line_width(lw*.55);x.stroke()
    def feathers(ax,ay,n,L,a0,da,flip=1,sc=1):
        for i in range(n):
            a=a0+da*i;l=L*(1-.17*i)*sc;ux,uy=math.cos(a)*flip,math.sin(a);nx,ny=-uy,ux
            bx,by=ax,ay+i*4.2*sc
            shape([(bx,by),(bx+ux*l*.55+nx*l*.27,by+uy*l*.55+ny*l*.27),(bx+ux*l,by+uy*l),(bx+ux*l*.42-nx*l*.22,by+uy*l*.42-ny*l*.22)],m[1],m[2],t[1])
    def gem(px,py,r):
        gr=cairo.RadialGradient(px,py,0,px,py,r*3.2);gr.add_color_stop_rgba(0,*g,.75);gr.add_color_stop_rgba(1,*g,0);x.set_source(gr);x.arc(px,py,r*3.2,0,7);x.fill()
        x.move_to(px,py-r*1.5);x.line_to(px+r,py);x.line_to(px,py+r*1.5);x.line_to(px-r,py);x.close_path()
        x.set_source_rgb(*g);x.fill_preserve();x.set_source_rgb(*t[0]);x.set_line_width(1.6);x.stroke()
        x.move_to(px-r*.35,py-r*.5);x.line_to(px+r*.1,py-r*.9);x.set_source_rgb(1,1,1);x.set_line_width(1);x.stroke()
    sx,sy=c['sh'][0]*w,c['sh'][1]*h;fx,fy=c['far'][0]*w,c['far'][1]*h
    if tier==2:
        feathers(sx+4,sy-1,3,36,math.radians(214),math.radians(-20))
        gem(sx+3,sy+4,4);gem(c['gem'][0]*w,c['gem'][1]*h,3.4)
    else:
        feathers(sx+5,sy-3,5,56,math.radians(228),math.radians(-17))
        gem(sx+3,sy+5,5.2);gem(c['gem'][0]*w,c['gem'][1]*h,4.4);gem(c['chest'][0]*w,c['chest'][1]*h,3.2)
        for kx,ky in c['knee']:gem(kx*w,ky*h,3)
    a=np.ndarray((h,w,4),np.uint8,sf.get_data()).astype(np.float32)/255;oa=a[...,3:4];oc=a[...,[2,1,0]]
    # 머리는 장식보다 앞에 둔다
    hd=np.zeros((h,w),np.float32)
    for p in c['head']:hd=np.maximum(hd,poly((h,w),p))
    hd=(hd*(img[...,3]>.5))[...,None];oa=oa*(1-hd);oc=oc*(1-hd)
    A=oa+img[...,3:4]*(1-oa);C=(oc+img[...,:3]*img[...,3:4]*(1-oa))/np.maximum(A,1e-4)
    return np.dstack([C,A[...,0]])
if __name__=='__main__':
    for n in HERO:
        for t in(1,2,3):make(n,t)
