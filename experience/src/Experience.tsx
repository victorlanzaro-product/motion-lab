import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { Application, BlurFilter, ColorMatrixFilter, Container, Graphics, Sprite, Texture } from 'pixi.js';
import { adaptFrame } from './adapter';
import { catmullRom, drawTube, glowOrb, hslHex } from './art';
import { MockSocket } from './mock';
import { motionConfig, hintVisible, nextScene, QualityGovernor, type Quality } from './state';
import { ParticlePool } from './particles';
import { canDrawTrail, handIsPinching, JointTracker, LightEasing, makeRing, pinchPoint, ringAt, RibbonTrail, targetLightLevel, type Ring } from './interactions';
import { debugGestureLabel, isIntentionalGesture } from './gestures';
import { type Frame, type Gesture, type Point, type Scene } from './types';
import './style.css';

type SocketLike = { onmessage: ((event: MessageEvent) => void) | null; close:()=>void };
const gestureGlyph:Record<string,string>={swipe_left:'←',swipe_right:'→',clap:'✦',both_arms_up:'✧',wave:'〰',arm_raised:'↑',arms_open:'✳',arms_crossed:'×'};
const gestureCopy:Record<string,string>={swipe_left:'←',swipe_right:'→',clap:'✦',both_arms_up:'✧',wave:'olá',arm_raised:'↑',arms_open:'✳',arms_crossed:'×'};

export function Experience(){
  const initialScene=(()=>{const candidate=new URLSearchParams(location.search).get('mockScene');return candidate==='Luz'||candidate==='Pinte no ar'?candidate:'Aurora';})();
  const root=useRef<HTMLDivElement>(null);const [scene,setScene]=useState<Scene>(initialScene);const sceneRef=useRef<Scene>(initialScene);
  const [frame,setFrame]=useState<Frame>({});const [gesture,setGesture]=useState<Gesture|null>(null);const [debug,setDebug]=useState(false);const [fps,setFps]=useState(0);const [quality,setQuality]=useState<Quality>({particles:720,glow:1,tier:'high'});const [title,setTitle]=useState(false);const [wipe,setWipe]=useState(false);
  const [reduced,setReduced]=useState(()=>window.matchMedia('(prefers-reduced-motion: reduce)').matches);const [guidanceSince,setGuidanceSince]=useState(()=>performance.now());
  const frameRef=useRef<Frame>({});const poolRef=useRef<ParticlePool|null>(null);const trailCountRef=useRef(0);
  useEffect(()=>{const media=window.matchMedia('(prefers-reduced-motion: reduce)'),change=()=>setReduced(media.matches);media.addEventListener('change',change);return()=>media.removeEventListener('change',change)},[]);
  useEffect(()=>{setGuidanceSince(performance.now())},[frame.guidance?.state]);
  useEffect(()=>{
    if(!root.current)return;let disposed=false;let app:Application;let socket:SocketLike;let cleanup=()=>{};let imageVersion=0,lastImage='';let decoded:CanvasImageSource|null=null;const mockMode=new URLSearchParams(location.search).get('mock')==='1';let lastCameraPaint=0;
    const cameraCanvas=document.createElement('canvas'),ctx=cameraCanvas.getContext('2d',{alpha:false})!;let cameraTexture:Texture;
    const art=new Container(),grade=new Graphics(),dim=new Graphics(),bodyGlow=new Graphics(),bodyCore=new Graphics(),particles=new Graphics(),ribbons=new Graphics(),shocks=new Graphics(),lamp=new Graphics();
    art.addChild(grade,dim,lamp,bodyGlow,bodyCore,ribbons,particles,shocks);bodyGlow.blendMode='add';particles.blendMode='add';ribbons.blendMode='add';shocks.blendMode='add';lamp.blendMode='add';
    const bodyBloom=new BlurFilter({strength:7,quality:2}),ribbonBloom=new BlurFilter({strength:6,quality:2});bodyGlow.filters=[bodyBloom];ribbons.filters=[ribbonBloom];
    let lastPoint:Record<string,Point>={};let lastDraw=performance.now(),fpsWindow=lastDraw,frames=0,lastFrameIndex=-1;const jointTracker=new JointTracker(),trails:Record<string,RibbonTrail>={'15':new RibbonTrail(),'16':new RibbonTrail()};const handVisuals:Record<string,{point:Point;openness:number;score:number;seenAt:number}>={};const bodyHistory:Array<{at:number;points:Record<string,Point>}>=[];const shockwaves:Ring[]=[];const governor=new QualityGovernor(),pool=new ParticlePool(720),lightEasing=new LightEasing();poolRef.current=pool;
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
        const rawBody=f.body??{},points=jointTracker.update(rawBody,now,150,motionConfig(reduced).interpolation),rawHands=f.hands??[];for(const hand of rawHands){const wrist=hand.points['0'],palm=hand.points['9']??wrist;if(palm)handVisuals[hand.side]={point:palm,openness:hand.openness??.5,score:hand.score??.8,seenAt:now};}
        const attract=f.guidance?.state==='no_body'||Object.keys(rawBody).length===0;const wrists=rawHands.map(hand=>hand.points['0']).filter((p):p is Point=>!!p);const bodyWrists=['15','16'].map(id=>points[id]).filter((p):p is Point=>!!p),light=lightEasing.update(targetLightLevel(wrists.length?wrists:bodyWrists),dt);grade.clear().rect(0,0,w,h).fill({color:sceneRef.current==='Luz'?0xffa94d:0x101324,alpha:sceneRef.current==='Luz'?.09+light*.17:.18});dim.clear();if(attract)dim.rect(0,0,w,h).fill({color:0x050611,alpha:.56});
        bodyGlow.clear();bodyCore.clear();particles.clear();ribbons.clear();shocks.clear();lamp.clear();
        const frameIndex=Number((f as Frame & {frame_index?:number}).frame_index??lastFrameIndex+1);
        if(frameIndex!==lastFrameIndex){if(Object.keys(points).length){bodyHistory.unshift({at:now,points:{...points}});while(bodyHistory.length>3)bodyHistory.pop();}lastFrameIndex=frameIndex;}
        if(!attract){bodyGlow.tint=bodyCore.tint=sceneRef.current==='Luz'?hslHex(205-light*165,.82,.82):0xffffff;for(let i=bodyHistory.length-1;i>=0;i--){const ghost=bodyHistory[i],age=(now-ghost.at)/260;if(age>1)continue;drawFigure(bodyGlow,ghost.points,w,h,(1-age)*.12,.82);}drawFigure(bodyGlow,points,w,h,1,1.25);drawFigure(bodyCore,points,w,h,1,.8);
          for(const [side,visual] of Object.entries(handVisuals)){const fade=Math.max(0,1-(now-visual.seenAt)/150);if(fade<=0){delete handVisuals[side];continue;}const size=8+(visual.openness??.5)*25;glowOrb(bodyGlow,visual.point.x*w,visual.point.y*h,size/23,side==='left'?0x5df5f0:0xc081ff,fade*(visual.score??.8));}
          if(sceneRef.current==='Aurora'){
            let active=pool.alive;const limit=displayQuality.particles;
            for(const id of ['15','16','13','14']){const p=points[id],live=rawBody[id];if(!p||!live){delete lastPoint[id];continue;}const hand=id==='15'||id==='16',old=lastPoint[id],speed=old?Math.hypot(p.x-old.x,p.y-old.y)*30:0;lastPoint[id]=p;if(active<limit){const n=Math.min(hand?7:2,limit-active),hue=hand?195-Math.min(160,speed*380):205;active+=pool.emit(p.x,p.y,hue,n);}}
            for(const hand of rawHands)if(handIsPinching(hand)){const target=pinchPoint(hand);if(target)pool.attract(target.x,target.y,.28,1.8,dt);}
            pool.update(dt);for(const p of pool.items){if(!p.active)continue;const color=hslHex(p.hue),fade=Math.min(1,p.life/.45,p.life/p.maxLife*1.8),radius=p.size*(.7+.3*p.life/p.maxLife)*displayQuality.glow;particles.circle(p.x*w,p.y*h,radius*3).fill({color,alpha:fade*.12});particles.circle(p.x*w,p.y*h,radius).fill({color,alpha:fade*.8});}
          } else if(sceneRef.current==='Pinte no ar'){
            for(const [id,trail] of Object.entries(trails)){trail.prune(now);const samples=trail.samples;for(let start=0;start<samples.length-1;start+=8){const chunk=samples.slice(start,Math.min(start+16,samples.length));if(chunk.length<2)continue;const age=chunk.reduce((n,p)=>n+(now-p.at),0)/chunk.length/1000,fade=Math.pow(Math.max(0,1-age/4),1.2),width=chunk.reduce((n,p)=>n+p.width,0)/chunk.length,color=hslHex((id==='15'?188:276)-Math.min(80,chunk.reduce((n,p)=>n+p.speed,0)/chunk.length*90)),path=catmullRom(chunk.map(p=>scalePoint(p,w,h)),3);drawTube(ribbons,path,width*2.2,color,fade*.42,false);drawTube(ribbons,path,width,color,fade*.9,false);ribbons.moveTo(path[0].x,path[0].y);for(const point of path.slice(1))ribbons.lineTo(point.x,point.y);ribbons.stroke({color,width:Math.max(3,width*.82),alpha:fade*.88});}}
          } else {
            const floor=h*.72,targets=wrists.length?wrists:bodyWrists,source={x:w*.82,y:h*.13};
            lamp.rect(0,0,w,h).fill({color:0x080710,alpha:.18});lamp.poly([{x:0,y:floor},{x:w,y:floor},{x:w,y:h},{x:0,y:h}]).fill({color:0x120d18,alpha:.72});
            lamp.moveTo(0,floor).lineTo(w,floor).stroke({color:0xffd399,width:2,alpha:.12+light*.28});
            for(let i=-2;i<=2;i++)lamp.moveTo(w*.5,floor).lineTo(w*(.5+i*.22),h).stroke({color:0xefa963,width:1,alpha:.035+light*.07});
            lamp.rect(w*.76,0,w*.24,floor).fill({color:0xffa84f,alpha:light*.055});
            lamp.circle(source.x,source.y+40,200+light*180).fill({color:0xffb960,alpha:.035+light*.13});lamp.circle(source.x,source.y+35,95+light*75).fill({color:0xffd28a,alpha:.06+light*.16});
            lamp.moveTo(source.x,source.y).lineTo(source.x,h*.32).stroke({color:0xffe1a8,width:5,alpha:.45});
            for(const wrist of targets){const target=scalePoint(wrist,w,h),spread=45+light*90;lamp.poly([source,{x:target.x-spread,y:target.y+spread*.55},{x:target.x+spread,y:target.y+spread*.55}]).fill({color:0xffc77a,alpha:.035+light*.11});lamp.ellipse(target.x,floor+22,95+light*95,20+light*24).fill({color:0xffbd66,alpha:.04+light*.18});}
          }
        }else pool.update(dt);trailCountRef.current=Object.values(trails).reduce((sum,trail)=>sum+trail.samples.length,0);
        for(let i=shockwaves.length-1;i>=0;i--){const ring=shockwaves[i],state=ringAt(ring,now);if(!state.active){shockwaves.splice(i,1);continue;}shocks.circle(ring.x*w,ring.y*h,state.radius).stroke({color:0xa2f8ff,width:2.1,alpha:state.alpha*.85});}
      };
      app.ticker.add(render);
      const resize=()=>{camera.width=app.renderer.width;camera.height=app.renderer.height;cameraCanvas.width=app.renderer.width;cameraCanvas.height=app.renderer.height;paintCamera();};window.addEventListener('resize',resize);
      const key=(e:KeyboardEvent)=>{if(e.key.toLowerCase()==='d')setDebug(v=>!v);if(e.key.toLowerCase()==='f'){if(document.fullscreenElement)void document.exitFullscreen();else void document.documentElement.requestFullscreen();}},dbl=()=>{if(!document.fullscreenElement)void document.documentElement.requestFullscreen();};window.addEventListener('keydown',key);root.current?.addEventListener('dblclick',dbl);cleanup=()=>{window.removeEventListener('resize',resize);window.removeEventListener('keydown',key);root.current?.removeEventListener('dblclick',dbl);};
      const onMessage=(event:MessageEvent)=>{try{const raw=JSON.parse(typeof event.data==='string'?event.data:'{}') as Record<string,unknown>;if(raw.type!=='frame')return;const f=adaptFrame(raw);if(!mockMode&&f.image?.base64&&f.image.base64!==lastImage){lastImage=f.image.base64;const id=++imageVersion,img=new Image();img.onload=()=>{if(id===imageVersion){decoded=img;paintCamera();}};img.src=`data:image/${f.image.format==='svg'?'svg+xml':'jpeg'};base64,${f.image.base64}`;}
        const body=f.body??{},handsAvailable=typeof f.hands_status?.available==='boolean'?f.hands_status.available:Array.isArray(f.hands);if(sceneRef.current==='Pinte no ar'){for(const [id,side] of [['15','left'],['16','right']] as const){const p=body[id],hand=f.hands?.find(candidate=>candidate.side===side),trail=trails[id];if(!p){trail.break();continue;}trail.sample(p,performance.now(),canDrawTrail(handsAvailable,hand));}}
        frameRef.current=f;setFrame(f);for(const g of f.gestures??[]){if(!isIntentionalGesture(g))continue;setGesture(g);if(g.name==='swipe_left'||g.name==='swipe_right'){sceneRef.current=nextScene(sceneRef.current,g.name==='swipe_left'?'left':'right');setScene(sceneRef.current);lastPoint={};for(const path of Object.values(trails))path.clear();setTitle(true);window.setTimeout(()=>setTitle(false),2100);}if(g.name==='both_arms_up'&&sceneRef.current==='Aurora'){const wrists=[body['15']??{x:.38,y:.48},body['16']??{x:.62,y:.48}],shoulders=[body['11'],body['12']].filter((p):p is Point=>!!p),chest=shoulders.length?{x:shoulders.reduce((n,p)=>n+p.x,0)/shoulders.length,y:shoulders.reduce((n,p)=>n+p.y,0)+.12}:{x:.5,y:.47};pool.items.forEach(p=>p.active=false);pool.emit(chest.x,chest.y,190,reduced?160:280,true);for(const p of wrists)pool.emit(p.x,p.y,190,reduced?40:100,true);shockwaves.push(makeRing(chest.x,chest.y,performance.now(),app.renderer.width,app.renderer.height));}if(g.name==='clap'&&sceneRef.current==='Pinte no ar'){for(const path of Object.values(trails))path.clear();lastPoint={};if(!reduced){setWipe(true);window.setTimeout(()=>setWipe(false),850);}}window.setTimeout(()=>setGesture(c=>c===g?null:c),1500);}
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
    {debug&&<aside className="debug">render {fps} fps · server {frame.fps??'—'} · {frame.guidance?.state??'sem sinal'}<br/>particles {poolRef.current?.alive??0} · trail samples {trailCountRef.current} · quality {quality.tier} · budget {quality.particles} · glow {quality.glow.toFixed(2)}×<br/>gestures: {(frame.gestures??[]).map(debugGestureLabel).join(', ')||'—'}</aside>}
  </main>;
}

function gesturePosition(gesture:Gesture,frame:Frame):CSSProperties{const body=frame.body??frame.landmarks??{},left=body['15'],right=body['16'];let p=gesture.side==='right'?right:gesture.side==='left'?left:undefined;if(!p&&gesture.name==='clap'&&left&&right)p={x:(left.x+right.x)/2,y:(left.y+right.y)/2};if(!p&&gesture.name==='both_arms_up'&&left&&right)p={x:(left.x+right.x)/2,y:(left.y+right.y)/2};if(!p)p=left??right??body['0'];return p?{left:`${p.x*100}%`,top:`${p.y*100}%`,right:'auto'}:{}}
