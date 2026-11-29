import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { Application, BlurFilter, ColorMatrixFilter, Container, Graphics, Sprite, Texture } from 'pixi.js';
import { adaptFrame } from './adapter';
import { catmullRom, drawTube, glowOrb, hslHex } from './art';
import { MockSocket } from './mock';
import { motionConfig, hintVisible, nextScene, QualityGovernor, type Quality } from './state';
import { ParticlePool } from './particles';
import { type Frame, type Gesture, type Point, type Scene } from './types';
import './style.css';

type SocketLike = { onmessage: ((event: MessageEvent) => void) | null; close:()=>void };
type BrushPoint = {point:Point;at:number;width:number;speed:number};
const gestureGlyph:Record<string,string>={swipe_left:'←',swipe_right:'→',clap:'✦',both_arms_up:'✧',wave:'〰',arm_raised:'↑',arms_open:'✳',arms_crossed:'×'};
const gestureCopy:Record<string,string>={swipe_left:'←',swipe_right:'→',clap:'✦',both_arms_up:'✧',wave:'olá',arm_raised:'↑',arms_open:'✳',arms_crossed:'×'};

export function Experience(){
  const root=useRef<HTMLDivElement>(null);const [scene,setScene]=useState<Scene>('Aurora');const sceneRef=useRef<Scene>('Aurora');
  const [frame,setFrame]=useState<Frame>({});const [gesture,setGesture]=useState<Gesture|null>(null);const [debug,setDebug]=useState(false);const [fps,setFps]=useState(0);const [quality,setQuality]=useState<Quality>({particles:720,glow:1,tier:'high'});const [title,setTitle]=useState(false);const [wipe,setWipe]=useState(false);
  const [reduced,setReduced]=useState(()=>window.matchMedia('(prefers-reduced-motion: reduce)').matches);const [guidanceSince,setGuidanceSince]=useState(()=>performance.now());
  const frameRef=useRef<Frame>({});const poolRef=useRef<ParticlePool|null>(null);
  useEffect(()=>{const media=window.matchMedia('(prefers-reduced-motion: reduce)'),change=()=>setReduced(media.matches);media.addEventListener('change',change);return()=>media.removeEventListener('change',change)},[]);
  useEffect(()=>{setGuidanceSince(performance.now())},[frame.guidance?.state]);
  useEffect(()=>{
    if(!root.current)return;let disposed=false;let app:Application;let socket:SocketLike;let cleanup=()=>{};let imageVersion=0,lastImage='';let decoded:CanvasImageSource|null=null;const mockMode=new URLSearchParams(location.search).get('mock')==='1';let lastCameraPaint=0;
    const cameraCanvas=document.createElement('canvas'),ctx=cameraCanvas.getContext('2d',{alpha:false})!;let cameraTexture:Texture;
    const art=new Container(),grade=new Graphics(),dim=new Graphics(),bodyGlow=new Graphics(),bodyCore=new Graphics(),particles=new Graphics(),ribbons=new Graphics(),shocks=new Graphics(),lamp=new Graphics();
    art.addChild(grade,dim,bodyGlow,bodyCore,ribbons,particles,shocks,lamp);bodyGlow.blendMode='add';particles.blendMode='add';ribbons.blendMode='add';shocks.blendMode='add';lamp.blendMode='add';
    const bodyBloom=new BlurFilter({strength:7,quality:2}),ribbonBloom=new BlurFilter({strength:6,quality:2});bodyGlow.filters=[bodyBloom];ribbons.filters=[ribbonBloom];
    const points:Record<string,Point>={},previous:Record<string,Point>={};let lastPoint:Record<string,Point>={};let lastDraw=performance.now(),fpsWindow=lastDraw,frames=0,lastFrameIndex=-1;const trails:Record<string,BrushPoint[]>={'15':[],'16':[]};const bodyHistory:Array<{at:number;points:Record<string,Point>}>=[];const shockwaves:Array<{x:number;y:number;at:number}>=[];const governor=new QualityGovernor(),pool=new ParticlePool(720);poolRef.current=pool;
    const noiseCanvas=document.createElement('canvas');noiseCanvas.width=64;noiseCanvas.height=64;const noiseCtx=noiseCanvas.getContext('2d')!,noiseData=noiseCtx.createImageData(64,64);for(let i=0;i<noiseData.data.length;i+=4){const n=Math.random()*255;noiseData.data[i]=noiseData.data[i+1]=noiseData.data[i+2]=n;noiseData.data[i+3]=70;}noiseCtx.putImageData(noiseData,0,0);
    const paintCamera=(time=performance.now())=>{if(!mockMode&&!decoded)return;const w=app.renderer.width,h=app.renderer.height;ctx.save();ctx.translate(w,0);ctx.scale(-1,1);if(mockMode){const x=w*(.45+.13*Math.sin(time*.00013)),y=h*(.45+.1*Math.cos(time*.00017)),r=Math.max(w,h)*.9,gradient=ctx.createRadialGradient(x,y,0,x,y,r);gradient.addColorStop(0,'#343a66');gradient.addColorStop(.45,'#1d2443');gradient.addColorStop(1,'#070a16');ctx.fillStyle=gradient;ctx.fillRect(0,0,w,h);ctx.globalAlpha=.08;ctx.fillStyle=ctx.createPattern(noiseCanvas,'repeat')!;ctx.fillRect(0,0,w,h);ctx.globalAlpha=1;}else{const source=decoded as HTMLImageElement,sw=source.naturalWidth||1280,sh=source.naturalHeight||720,scale=Math.max(w/sw,h/sh),dw=sw*scale,dh=sh*scale;ctx.drawImage(source,(w-dw)/2,(h-dh)/2,dw,dh);}ctx.restore();cameraTexture.source.update();lastCameraPaint=time;};
    const scalePoint=(p:Point,w:number,h:number)=>({x:p.x*w,y:p.y*h});
    const drawFigure=(g:Graphics,pts:Record<string,Point>,w:number,h:number,alpha:number,widthFactor=1)=>{
      const val=(id:number)=>pts[String(id)]?scalePoint(pts[String(id)],w,h):null;
      const arms=[[11,13,15],[12,14,16]],legs=[[23,25,27,31],[24,26,28,32]];
      for(const chain of [...arms,...legs]){const path=chain.map(val).filter((p):p is {x:number;y:number}=>p!==null);if(path.length>=2){const visibility=Math.min(...chain.map(id=>pts[String(id)]?.v??.8));drawTube(g,path,32*widthFactor,0x429dce,alpha*visibility*.1);drawTube(g,path,22*widthFactor,0x77d9ed,alpha*visibility*.27);drawTube(g,path,13*widthFactor,0xc5f8ff,alpha*visibility*.58);}}
      const ls=val(11),rs=val(12),lh=val(23),rh=val(24);
      if(ls&&rs&&lh&&rh){const center=(ls.x+rs.x)/2,shoulderHalf=Math.abs(ls.x-rs.x)*.58,hipHalf=Math.abs(lh.x-rh.x)*.42,midY=(ls.y+lh.y+rs.y+rh.y)/4,side=ls.x>rs.x?1:-1,leftTop={x:center+side*shoulderHalf,y:ls.y+h*.045},rightTop={x:center-side*shoulderHalf,y:rs.y+h*.045},leftMid={x:center+side*hipHalf,y:midY},rightMid={x:center-side*hipHalf,y:midY},silhouette=catmullRom([ls,leftTop,leftMid,lh,rh,rightMid,rightTop,rs],4);g.poly(silhouette).fill({color:0x4dcbdf,alpha:alpha*.12});const centerY=(ls.y+rs.y+lh.y+rh.y)/4;g.poly(silhouette.map(p=>({x:center+(p.x-center)*.48,y:centerY+(p.y-centerY)*.72}))).fill({color:0x93eafa,alpha:alpha*.06});}
      const nose=val(0);if(nose)glowOrb(g,nose.x,nose.y,1.2,0x87dfff,alpha*.8);
      for(const id of [15,16]){const hand=val(id);if(hand){glowOrb(g,hand.x,hand.y,1.05,id===15?0x9bfaff:0x9aaaff,alpha);g.circle(hand.x,hand.y,3.7).fill({color:0xe9ffff,alpha:alpha*.6});}}
    };
    void (async()=>{
      app=new Application();await app.init({resizeTo:root.current!,background:'#080914',antialias:true,autoDensity:true,resolution:Math.min(devicePixelRatio,2)});if(disposed){app.destroy(true);return;}
      root.current!.appendChild(app.canvas);cameraCanvas.width=app.renderer.width;cameraCanvas.height=app.renderer.height;cameraTexture=Texture.from(cameraCanvas);const camera=new Sprite(cameraTexture);camera.width=app.renderer.width;camera.height=app.renderer.height;const gradeFilter=new ColorMatrixFilter();gradeFilter.saturate(.6,false);gradeFilter.brightness(.78,true);camera.filters=[gradeFilter];app.stage.addChild(camera,art);if(mockMode)paintCamera();
      let lastRendererWidth=0,lastRendererHeight=0;const render=()=>{const f=frameRef.current,w=app.renderer.width,h=app.renderer.height,now=performance.now(),dt=Math.min((now-lastDraw)/1000,.05);lastDraw=now;frames++;if(w!==lastRendererWidth||h!==lastRendererHeight){lastRendererWidth=w;lastRendererHeight=h;camera.width=w;camera.height=h;cameraCanvas.width=w;cameraCanvas.height=h;paintCamera(now);}const nextQuality=governor.update(dt*1000),displayQuality=reduced?{particles:motionConfig(true).particleLimit,glow:.42,tier:'reduced' as const}:nextQuality;bodyBloom.strength=7*displayQuality.glow;ribbonBloom.strength=6*displayQuality.glow;if(now-fpsWindow>=500){const current=Math.round(frames*1000/(now-fpsWindow));setFps(current);setQuality(displayQuality);frames=0;fpsWindow=now;}if(mockMode&&now-lastCameraPaint>50)paintCamera(now);
        const rawBody=f.body??{};for(const [id,p] of Object.entries(rawBody)){const before=points[id]??p;previous[id]=before;points[id]={x:before.x+(p.x-before.x)*motionConfig(reduced).interpolation,y:before.y+(p.y-before.y)*motionConfig(reduced).interpolation,v:p.v};}
        const attract=f.guidance?.state==='no_body'||Object.keys(rawBody).length===0;grade.clear().rect(0,0,w,h).fill({color:0x101324,alpha:.18});dim.clear();if(attract)dim.rect(0,0,w,h).fill({color:0x050611,alpha:.56});
        bodyGlow.clear();bodyCore.clear();particles.clear();ribbons.clear();shocks.clear();lamp.clear();
        const frameIndex=Number((f as Frame & {frame_index?:number}).frame_index??lastFrameIndex+1);
        if(frameIndex!==lastFrameIndex){if(Object.keys(points).length){bodyHistory.unshift({at:now,points:{...points}});while(bodyHistory.length>3)bodyHistory.pop();}lastFrameIndex=frameIndex;}
        if(!attract){for(let i=bodyHistory.length-1;i>=0;i--){const ghost=bodyHistory[i],age=(now-ghost.at)/260;if(age>1)continue;drawFigure(bodyGlow,ghost.points,w,h,(1-age)*.12,.82);}drawFigure(bodyGlow,points,w,h,1,1.25);drawFigure(bodyCore,points,w,h,1,.8);
          if(sceneRef.current==='Aurora'){
            let active=pool.alive;const limit=displayQuality.particles;
            for(const id of ['15','16','13','14']){const p=points[id];if(!p)continue;const hand=id==='15'||id==='16',old=lastPoint[id],speed=old?Math.hypot(p.x-old.x,p.y-old.y)*30:0;lastPoint[id]=p;if(active<limit){const n=Math.min(hand?7:2,limit-active),hue=hand?195-Math.min(160,speed*380):205;active+=pool.emit(p.x,p.y,hue,n);}}
            pool.update(dt);for(const p of pool.items){if(!p.active)continue;const color=hslHex(p.hue),fade=Math.min(1,p.life/.45,p.life/p.maxLife*1.8),radius=p.size*(.7+.3*p.life/p.maxLife)*displayQuality.glow;particles.circle(p.x*w,p.y*h,radius*3).fill({color,alpha:fade*.12});particles.circle(p.x*w,p.y*h,radius).fill({color,alpha:fade*.8});}
          } else if(sceneRef.current==='Pinte no ar'){
            for(const [id,trail] of Object.entries(trails)){while(trail.length&&now-trail[0].at>4000)trail.shift();for(let start=0;start<trail.length-1;start+=9){const chunk=trail.slice(start,Math.min(start+16,trail.length));if(chunk.length<2)continue;const age=chunk.reduce((n,p)=>n+(now-p.at),0)/chunk.length/1000,fade=Math.pow(Math.max(0,1-age/4),1.2),width=chunk.reduce((n,p)=>n+p.width,0)/chunk.length,color=hslHex((id==='15'?188:276)-Math.min(80,chunk.reduce((n,p)=>n+p.speed,0)/chunk.length*90)),path=catmullRom(chunk.map(p=>scalePoint(p.point,w,h)),3);drawTube(ribbons,path,width*2.2,color,fade*.42,false);drawTube(ribbons,path,width,color,fade*.9,false);}}
          } else {const wrists=['15','16'].map(id=>points[id]).filter(Boolean);const average=wrists.length?wrists.reduce((n,p)=>n+p.y,0)/wrists.length:.5,power=Math.max(.12,Math.min(.9,1-average));lamp.circle(w*.78,h*.28,300*power).fill({color:0xffbd67,alpha:.08});lamp.circle(w*.78,h*.28,170*power).fill({color:0xffd895,alpha:.12});lamp.moveTo(w*.78,h*.03).lineTo(w*.78,h*.27).stroke({color:0xffe5b0,width:8,alpha:.32});lamp.circle(w*.78,h*.29,56*power).fill({color:0xffd98a,alpha:.48});}
        }else pool.update(dt);
        for(let i=shockwaves.length-1;i>=0;i--){const s=shockwaves[i],age=(now-s.at)/700;if(age>=1){shockwaves.splice(i,1);continue;}shocks.circle(s.x*w,s.y*h,20+age*420).stroke({color:0xa2f8ff,width:(1-age)*7,alpha:(1-age)*.8});}
      };
      app.ticker.add(render);
      const resize=()=>{camera.width=app.renderer.width;camera.height=app.renderer.height;cameraCanvas.width=app.renderer.width;cameraCanvas.height=app.renderer.height;paintCamera();};window.addEventListener('resize',resize);
      const key=(e:KeyboardEvent)=>{if(e.key.toLowerCase()==='d')setDebug(v=>!v);if(e.key.toLowerCase()==='f'){if(document.fullscreenElement)void document.exitFullscreen();else void document.documentElement.requestFullscreen();}},dbl=()=>{if(!document.fullscreenElement)void document.documentElement.requestFullscreen();};window.addEventListener('keydown',key);root.current?.addEventListener('dblclick',dbl);cleanup=()=>{window.removeEventListener('resize',resize);window.removeEventListener('keydown',key);root.current?.removeEventListener('dblclick',dbl);};
      const onMessage=(event:MessageEvent)=>{try{const raw=JSON.parse(typeof event.data==='string'?event.data:'{}') as Record<string,unknown>;if(raw.type!=='frame')return;const f=adaptFrame(raw);if(!mockMode&&f.image?.base64&&f.image.base64!==lastImage){lastImage=f.image.base64;const id=++imageVersion,img=new Image();img.onload=()=>{if(id===imageVersion){decoded=img;paintCamera();}};img.src=`data:image/${f.image.format==='svg'?'svg+xml':'jpeg'};base64,${f.image.base64}`;}
        const body=f.body??{};if(sceneRef.current==='Pinte no ar'&&Object.keys(body).length){for(const id of ['15','16']){const p=body[id],prev=lastPoint[id],path=trails[id];if(p&&prev){const speed=Math.hypot(p.x-prev.x,p.y-prev.y)*30;path.push({point:p,at:performance.now(),width:9+Math.min(12,speed*18),speed});}if(p)lastPoint[id]=p;}}
        frameRef.current=f;setFrame(f);for(const g of f.gestures??[]){setGesture(g);if(g.name==='swipe_left'||g.name==='swipe_right'){sceneRef.current=nextScene(sceneRef.current,g.name==='swipe_left'?'left':'right');setScene(sceneRef.current);lastPoint={};for(const path of Object.values(trails))path.length=0;setTitle(true);window.setTimeout(()=>setTitle(false),2100);}if(g.name==='both_arms_up'&&sceneRef.current==='Aurora'){const hands=[body['15']??{x:.38,y:.48},body['16']??{x:.62,y:.48}],perHand=reduced?80:210;pool.items.forEach(p=>p.active=false);for(const p of hands){pool.emit(p.x,p.y,190,perHand,true);shockwaves.push({x:p.x,y:p.y,at:performance.now()});}}if(g.name==='clap'&&sceneRef.current==='Pinte no ar'){for(const path of Object.values(trails))path.length=0;lastPoint={};if(!reduced){setWipe(true);window.setTimeout(()=>setWipe(false),850);}}window.setTimeout(()=>setGesture(c=>c===g?null:c),1500);}
      }catch{/* malformed messages are ignored */}};
      socket=mockMode?new MockSocket():new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/ws`) as unknown as SocketLike;socket.onmessage=onMessage;
    })();
    return()=>{disposed=true;cleanup();socket?.close();if(app)app.destroy(true,{children:true,texture:true,textureSource:true});};
  },[reduced]);
  const attract=frame.guidance?.state==='no_body'||(!frame.body&&!frame.landmarks)||!Object.keys(frame.body??frame.landmarks??{}).length;
  const nonready=frame.guidance?.state&&frame.guidance.state!=='ready';const showHint=hintVisible(nonready?frame.guidance?.state:undefined,guidanceSince,performance.now(),attract);
  const hintText=frame.guidance?.state==='partial'?'Enquadre seu corpo inteiro':frame.guidance?.state==='too_far'?'Chegue um pouco mais perto':frame.guidance?.state==='too_close'?'Afaste-se um pouco':'Ajuste sua posição';
  return <main className="experience" ref={root}><div className="vignette" aria-hidden="true"/>
    {attract&&<section className="invite"><span className="invite-orbit"/><p>UMA EXPERIÊNCIA DE MOVIMENTO</p><h1>Aproxime-se</h1><span className="invite-line"/><div className="invite-caption">Seu movimento acende o espaço</div></section>}
    {showHint&&<div className="hint">{hintText}</div>}
    {title&&<div className="scene-toast"><span>EXPERIÊNCIA</span><strong>{scene}</strong></div>}
    {scene==='Luz'&&gesture?.name==='wave'&&<div className="hello">olá<span>✦</span></div>}
    {wipe&&<div className="wipe"/>}
    {gesture&&<div className="gesture-feedback" style={gesturePosition(gesture,frame)} key={`${gesture.name}-${gesture.frame_index}`}><span className="gesture-ripple"/><strong>{gestureCopy[gesture.name]??gestureGlyph[gesture.name]??'✦'}</strong></div>}
    <div className={`brand ${attract?'quiet':''}`}><i/> MOTION LAB</div>
    {debug&&<aside className="debug">render {fps} fps · server {frame.fps??'—'} · {frame.guidance?.state??'sem sinal'}<br/>particles {poolRef.current?.alive??0} · quality {quality.tier} · budget {quality.particles} · glow {quality.glow.toFixed(2)}×<br/>gestures: {(frame.gestures??[]).map(g=>g.name).join(', ')||'—'}</aside>}
  </main>;
}

function gesturePosition(gesture:Gesture,frame:Frame):CSSProperties{const body=frame.body??frame.landmarks??{},left=body['15'],right=body['16'];let p=gesture.side==='right'?right:gesture.side==='left'?left:undefined;if(!p&&gesture.name==='clap'&&left&&right)p={x:(left.x+right.x)/2,y:(left.y+right.y)/2};if(!p&&gesture.name==='both_arms_up'&&left&&right)p={x:(left.x+right.x)/2,y:(left.y+right.y)/2};if(!p)p=left??right??body['0'];return p?{left:`${p.x*100}%`,top:`${p.y*100}%`,right:'auto'}:{}}
