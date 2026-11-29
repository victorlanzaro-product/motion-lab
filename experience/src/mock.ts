import type { Frame } from './types';
const gestures = ['swipe_left','clap','both_arms_up','wave'] as const;
const MOCK_IMAGE = btoa('<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720"><defs><radialGradient id="g" gradientUnits="userSpaceOnUse" cx="660" cy="320" r="540"><stop stop-color="#59618f"/><stop offset=".52" stop-color="#262d55"/><stop offset="1" stop-color="#080b19"/><animate attributeName="cx" values="500;780;500" dur="13s" repeatCount="indefinite"/></radialGradient><filter id="n"><feTurbulence type="fractalNoise" baseFrequency=".6" numOctaves="2" seed="4"><animate attributeName="baseFrequency" values=".5;.72;.5" dur="9s" repeatCount="indefinite"/></feTurbulence><feColorMatrix type="saturate" values="0"/><feComponentTransfer><feFuncA type="table" tableValues="0 .11"/></feComponentTransfer><feBlend in="SourceGraphic" mode="screen"/></filter></defs><rect width="1280" height="720" fill="url(#g)"/><rect width="1280" height="720" filter="url(#n)" opacity=".12"/></svg>');
export class MockSocket {
  onmessage: ((event: MessageEvent) => void) | null = null;
  onopen: (() => void) | null = null;
  readyState = 1;
  private timer: number;
  private i = Number(new URLSearchParams(location.search).get('mockFrame')??0);
  constructor() { window.setTimeout(()=>this.onopen?.(),0); this.timer=window.setInterval(()=>this.tick(),33); }
  private tick() {
    this.i++; const t=this.i/30; const phase=this.i%360; const absent=this.i<45||(phase>=300&&phase<345);
    // Figure-eight wrist paths give Pinte a readable drawing even without a camera.
    const loopX=.16*Math.sin(t*1.9), loopY=.13*Math.sin(t*3.8),armsRaised=this.i%720>=360;
    const arm=(x:number,y:number)=>({x,y,v:.96});
    const body: Record<string,{x:number;y:number;v:number}>={0:arm(.5,.2),11:arm(.56,.33),12:arm(.44,.33),13:arm(.62+loopX*.5,armsRaised?.27:.48+loopY*.45),14:arm(.38-loopX*.5,armsRaised?.27:.48+loopY*.45),15:arm(.68+loopX,armsRaised?.19:.57+loopY),16:arm(.32-loopX,armsRaised?.19:.57+loopY),23:arm(.55,.65),24:arm(.45,.65),25:arm(.56,.82),26:arm(.44,.82),27:arm(.57,.96),28:arm(.43,.96)};
    const name=gestures[Math.floor(this.i/180)%gestures.length];
    const g = this.i%180===0 ? [{name,side:name==='swipe_left'||name==='wave'?'right':null,frame_index:this.i}] : [];
    const pinching=phase>=70&&phase<180;
    const hand=(side:'left'|'right',key:'15'|'16')=>{const wrist=body[key],direction=side==='left'?1:-1,thumb={x:wrist.x+direction*(pinching?.006:.035),y:wrist.y-.01},index={x:wrist.x+direction*(pinching?.009:.065),y:wrist.y-.035};return {side,score:.96,points:{'0':wrist,'4':thumb,'8':index,'9':{x:wrist.x,y:wrist.y-.055}},pinch:pinching?.12:.78,openness:pinching?.12:.72};};
    const frame:Frame={image:{format:'svg',base64:MOCK_IMAGE,width:1280,height:720},body:absent?{}:body,hands:absent?[]:[hand('left','15'),hand('right','16')],hands_status:{available:true,reason:null},gestures:g,guidance:{state:absent?'no_body':'ready',stable:!absent},fps:30};
    this.onmessage?.({data:JSON.stringify({type:'frame',...frame})} as MessageEvent);
  }
  close(){window.clearInterval(this.timer);this.readyState=3;}
}
