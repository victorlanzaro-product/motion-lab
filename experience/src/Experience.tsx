import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { Application, Container, Graphics, Sprite, Texture } from 'pixi.js';
import { adaptFrame } from './adapter';
import { MockSocket } from './mock';
import { motionConfig, hintVisible, nextScene } from './state';
import { ParticlePool } from './particles';
import { CONNECTIONS, type Frame, type Gesture, type Point, type Scene } from './types';
import './style.css';

type SocketLike = { onmessage: ((event: MessageEvent) => void) | null; onopen: (()=>void)|null; onclose?: (()=>void)|null; close:()=>void };
const gestureGlyph: Record<string,string> = { swipe_left:'←',swipe_right:'→',clap:'✦',both_arms_up:'✧',wave:'〰',arm_raised:'↑',arms_open:'✳',arms_crossed:'×' };
const gestureCopy: Record<string,string> = { swipe_left:'←',swipe_right:'→',clap:'✦',both_arms_up:'✧',wave:'olá',arm_raised:'↑',arms_open:'✳',arms_crossed:'×' };

export function Experience() {
  const root=useRef<HTMLDivElement>(null); const [scene,setScene]=useState<Scene>('Aurora'); const sceneRef=useRef<Scene>('Aurora');
  const [frame,setFrame]=useState<Frame>({}); const [gesture,setGesture]=useState<Gesture|null>(null); const [debug,setDebug]=useState(false); const [fps,setFps]=useState(0); const [title,setTitle]=useState(false);
  const [reduced,setReduced]=useState(()=>window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [wipe,setWipe]=useState(false);
  const [guidanceSince,setGuidanceSince]=useState(()=>performance.now());
  useEffect(()=>{setGuidanceSince(performance.now())},[frame.guidance?.state]);
  const frameRef=useRef<Frame>({}); const poolRef=useRef<ParticlePool|null>(null);
  useEffect(()=>{const m=window.matchMedia('(prefers-reduced-motion: reduce)'); const cb=()=>setReduced(m.matches);m.addEventListener('change',cb);return()=>m.removeEventListener('change',cb)},[]);
  useEffect(()=>{
    if(!root.current)return; let disposed=false; let app:Application; let socket:SocketLike; let removeListeners=()=>{}; let imageVersion=0; let lastImage=''; let decoded:CanvasImageSource|null=null;
    const canvas=document.createElement('canvas'); const ctx=canvas.getContext('2d',{alpha:false})!; let cameraTexture:Texture;
    const layer=new Container(); const bg=new Graphics(); const lines=new Graphics(); const effects=new Graphics(); const lamp=new Graphics(); layer.addChild(bg,lines,effects,lamp);
    const points:Record<string,Point>={}; let lastPoint:Record<string,Point>={}; let lastDraw=performance.now(); let fpsWindow=performance.now(),frames=0; let lastFrameIndex=-1; const strokes:Array<{a:Point;b:Point;at:number;side:string}> = [];
    const pool=new ParticlePool(motionConfig(reduced).particleLimit);poolRef.current=pool;
    const paintCamera=()=>{if(!decoded)return; const w=app.renderer.width,h=app.renderer.height; canvas.width=w;canvas.height=h;ctx.save();ctx.translate(w,0);ctx.scale(-1,1);const sw=(decoded as HTMLImageElement).naturalWidth||(decoded as HTMLVideoElement).videoWidth||(decoded as HTMLCanvasElement).width||1280;const sh=(decoded as HTMLImageElement).naturalHeight||(decoded as HTMLVideoElement).videoHeight||(decoded as HTMLCanvasElement).height||720;const scale=Math.max(w/sw,h/sh),dw=sw*scale,dh=sh*scale;ctx.drawImage(decoded, (w-dw)/2,(h-dh)/2,dw,dh);ctx.restore();cameraTexture.source.update();};
    void (async()=>{app=new Application();await app.init({resizeTo:root.current!,background:'#080914',antialias:true,autoDensity:true,resolution:Math.min(devicePixelRatio,2)});if(disposed){app.destroy(true);return;}root.current!.appendChild(app.canvas);canvas.width=app.renderer.width;canvas.height=app.renderer.height;cameraTexture=Texture.from(canvas);const sprite=new Sprite(cameraTexture);sprite.width=app.renderer.width;sprite.height=app.renderer.height;app.stage.addChild(sprite,layer);
      const render=()=>{const f=frameRef.current;const w=app.renderer.width,h=app.renderer.height;const now=performance.now();const dt=Math.min((now-lastDraw)/1000,.05);lastDraw=now;frames++;if(now-fpsWindow>500){setFps(Math.round(frames*1000/(now-fpsWindow)));frames=0;fpsWindow=now;}
        const body=f.body??{};for(const [k,p] of Object.entries(body)){const old=points[k]??p;points[k]={x:old.x+(p.x-old.x)*motionConfig(reduced).interpolation,y:old.y+(p.y-old.y)*motionConfig(reduced).interpolation,v:p.v};}
        const attract=f.guidance?.state==='no_body'||Object.keys(body).length===0;bg.clear();if(attract)bg.rect(0,0,w,h).fill({color:0x050611,alpha:.53});
        lines.clear();effects.clear();lamp.clear();
        const frameIndex=Number((f as Frame & {frame_index?:number}).frame_index??lastFrameIndex+1);
        if(sceneRef.current==='Pinte no ar'&&frameIndex!==lastFrameIndex){for(const id of ['15','16']){const point=points[id];const prev=lastPoint[id];if(point&&prev)strokes.push({a:prev,b:point,at:now,side:id});if(point)lastPoint[id]=point;}lastFrameIndex=frameIndex;}
        if(!attract){for(const [a,b] of CONNECTIONS){const p=points[String(a)],q=points[String(b)];if(!p||!q)continue;const alpha=Math.min(p.v??.8,q.v??.8);lines.moveTo(p.x*w,p.y*h).lineTo(q.x*w,q.y*h).stroke({color:0x4daaff,width:13,alpha:alpha*.07});lines.moveTo(p.x*w,p.y*h).lineTo(q.x*w,q.y*h).stroke({color:0x7eeaff,width:5,alpha:alpha*.22});lines.moveTo(p.x*w,p.y*h).lineTo(q.x*w,q.y*h).stroke({color:0xd8fbff,width:1.5,alpha:alpha*.85});}
          for(const [id,p] of Object.entries(points)){const a=p.v??.8;lines.circle(p.x*w,p.y*h,id==='0'?20:9).fill({color:0x55defe,alpha:a*.11});lines.circle(p.x*w,p.y*h,id==='0'?11:3.1).fill({color:0xe8fcff,alpha:a*.9});if(id==='0')lines.circle(p.x*w,p.y*h,22).stroke({color:0xb7edff,width:1,alpha:.3});}
          if(sceneRef.current==='Aurora') {for(const id of ['15','16']){const p=points[id];if(!p)continue;const old=lastPoint[id];const speed=old?Math.hypot(p.x-old.x,p.y-old.y)*1300:0;pool.emit(p.x,p.y,190+Math.min(speed*9,120),reduced?1:3);lastPoint[id]=p;}pool.update(dt);for(const p of pool.items)if(p.active){effects.circle(p.x*w,p.y*h,p.size*(.7+p.life/p.maxLife)).fill({color:Math.round(p.hue),alpha:Math.min(1,p.life/p.maxLife)*.8});}}
          else if(sceneRef.current==='Pinte no ar'){for(let i=strokes.length-1;i>=0;i--){const s=strokes[i],age=(now-s.at)/1000;if(age>3.5){strokes.splice(i,1);continue;}const alpha=(1-age/3.5)*.82;const color=s.side==='15'?0xffd7aa:0xb5f6ff;effects.moveTo(s.a.x*w,s.a.y*h).lineTo(s.b.x*w,s.b.y*h).stroke({color,width:9,alpha:alpha*.2});effects.moveTo(s.a.x*w,s.a.y*h).lineTo(s.b.x*w,s.b.y*h).stroke({color,width:2.8,alpha});}}
          else {const wrists=['15','16'].map(id=>points[id]).filter(Boolean);const average=wrists.length?wrists.reduce((n,p)=>n+p.y,0)/wrists.length:.5;const power=Math.max(.12,Math.min(.9,1-average));lamp.circle(w*.78,h*.28,Math.max(120,300*power)).fill({color:0xffd99b,alpha:.06+power*.1});lamp.moveTo(w*.78,h*.05).lineTo(w*.78,h*.27).stroke({color:0xffe6b3,width:4,alpha:.8});lamp.circle(w*.78,h*.29,Math.max(28,55*power)).fill({color:0xffd98a,alpha:.2+power*.4});}
        } else pool.update(dt);
      };
      app.ticker.add(render);
      const resize=()=>{if(app){canvas.width=app.renderer.width;canvas.height=app.renderer.height;cameraTexture.source.update();paintCamera();}};window.addEventListener('resize',resize);
      const onMessage=(event:MessageEvent)=>{try{const raw=JSON.parse(typeof event.data==='string'?event.data:'{}') as Record<string,unknown>;if(raw.type!=='frame')return;const f=adaptFrame(raw);if(f.image?.base64&&f.image.base64!==lastImage){lastImage=f.image.base64;const id=++imageVersion;const img=new Image();img.onload=()=>{if(id===imageVersion){decoded=img;paintCamera();}};img.src=`data:image/${f.image.format==='svg'?'svg+xml':'jpeg'};base64,${f.image.base64}`;}frameRef.current=f;setFrame(f);for(const g of f.gestures??[]){setGesture(g);if(g.name==='swipe_left'||g.name==='swipe_right'){const direction=g.name==='swipe_left'?'left':'right';sceneRef.current=nextScene(sceneRef.current,direction);setScene(sceneRef.current);lastPoint={};setTitle(true);window.setTimeout(()=>setTitle(false),1600);}if(g.name==='both_arms_up'&&sceneRef.current==='Aurora'){const p=f.body?.['15']??{x:.5,y:.4};pool.emit(p.x,p.y,210,reduced?40:280);}if(g.name==='clap'&&sceneRef.current==='Pinte no ar'){lastPoint={};strokes.length=0;if(!reduced){setWipe(true);window.setTimeout(()=>setWipe(false),700);}}if(g.name==='wave'&&sceneRef.current==='Luz')setGesture({...g,name:'wave'});window.setTimeout(()=>setGesture(cur=>cur===g?null:cur),1450);}}catch{/* Ignore malformed frames. */}};
      if(new URLSearchParams(location.search).get('mock')==='1'){socket=new MockSocket();}else{const proto=location.protocol==='https:'?'wss':'ws';socket=new WebSocket(`${proto}://${location.host}/ws`) as unknown as SocketLike;}socket.onmessage=onMessage;
      const key=(e:KeyboardEvent)=>{if(e.key.toLowerCase()==='d')setDebug(v=>!v);if(e.key.toLowerCase()==='f'){if(document.fullscreenElement)void document.exitFullscreen();else void document.documentElement.requestFullscreen();}};const dbl=()=>{if(!document.fullscreenElement)void document.documentElement.requestFullscreen();};window.addEventListener('keydown',key);root.current?.addEventListener('dblclick',dbl);
      removeListeners=()=>{window.removeEventListener('resize',resize);window.removeEventListener('keydown',key);root.current?.removeEventListener('dblclick',dbl);};
    })();
    return()=>{disposed=true;removeListeners();socket?.close();if(app)app.destroy(true,{children:true,texture:true,textureSource:true});};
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
    {debug&&<aside className="debug">{fps} fps · servidor {frame.fps??'—'} · {frame.guidance?.state??'sem sinal'} · partículas {poolRef.current?.alive??0}<br/>gestos: {(frame.gestures??[]).map(g=>g.name).join(', ')||'—'}</aside>}
  </main>;
}

function gesturePosition(gesture:Gesture,frame:Frame):CSSProperties {
  const body=frame.body??frame.landmarks??{}; const id=gesture.side==='right'?'16':gesture.side==='left'?'15':gesture.name==='clap'?'15':'0';const p=body[id]??body['15']??body['0'];
  return p?{left:`${p.x*100}%`,top:`${p.y*100}%`,right:'auto'}:{};
}
