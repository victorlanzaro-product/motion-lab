import type { Frame } from './types';
const gestures = ['swipe_left','clap','both_arms_up','wave'] as const;
const MOCK_IMAGE = btoa('<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720"><defs><radialGradient id="g" gradientUnits="userSpaceOnUse" cx="660" cy="320" r="540"><stop stop-color="#59618f"/><stop offset=".52" stop-color="#262d55"/><stop offset="1" stop-color="#080b19"/><animate attributeName="cx" values="500;780;500" dur="13s" repeatCount="indefinite"/></radialGradient><filter id="n"><feTurbulence type="fractalNoise" baseFrequency=".6" numOctaves="2" seed="4"><animate attributeName="baseFrequency" values=".5;.72;.5" dur="9s" repeatCount="indefinite"/></feTurbulence><feColorMatrix type="saturate" values="0"/><feComponentTransfer><feFuncA type="table" tableValues="0 .11"/></feComponentTransfer><feBlend in="SourceGraphic" mode="screen"/></filter></defs><rect width="1280" height="720" fill="url(#g)"/><rect width="1280" height="720" filter="url(#n)" opacity=".12"/></svg>');
export class MockSocket {
  onmessage: ((event: MessageEvent) => void) | null = null;
  onopen: (() => void) | null = null;
  readyState = 1;
  private timer: number;
  private i = 0;
  constructor() { window.setTimeout(()=>this.onopen?.(),0); this.timer=window.setInterval(()=>this.tick(),33); }
  private tick() {
    this.i++; const t=this.i/30; const phase=this.i%360; const absent=this.i<45||(phase>=300&&phase<345);
    const a=Math.sin(t*1.3), b=Math.sin(t*1.3+1.7);
    const arm=(x:number,y:number)=>({x,y,v:.96});
    const body: Record<string,{x:number;y:number;v:number}>={0:arm(.5,.2),11:arm(.56,.33),12:arm(.44,.33),13:arm(.62+a*.035,.48+a*.05),14:arm(.38+b*.035,.48+b*.05),15:arm(.68+a*.12,.58+a*.16),16:arm(.32+b*.12,.58+b*.16),23:arm(.55,.65),24:arm(.45,.65),25:arm(.56,.82),26:arm(.44,.82),27:arm(.57,.96),28:arm(.43,.96)};
    const name=gestures[Math.floor(this.i/180)%gestures.length];
    const g = this.i%180===0 ? [{name,side:name==='swipe_left'||name==='wave'?'right':null,frame_index:this.i}] : [];
    const frame:Frame={image:{format:'svg',base64:MOCK_IMAGE,width:1280,height:720},body:absent?{}:body,gestures:g,guidance:{state:absent?'no_body':'ready',stable:!absent},fps:30};
    this.onmessage?.({data:JSON.stringify({type:'frame',...frame})} as MessageEvent);
  }
  close(){window.clearInterval(this.timer);this.readyState=3;}
}
