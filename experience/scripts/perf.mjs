import { chromium } from 'playwright';
const browser = await chromium.launch({headless:true,args:['--use-gl=angle','--use-angle=swiftshader']});
const page = await browser.newPage({viewport:{width:1280,height:720}}); await page.goto('http://127.0.0.1:4173/?mock=1');
await page.locator('.brand').waitFor(); await page.keyboard.press('d');
let result=''; const until=Date.now()+25000;
while(Date.now()<until){result=await page.locator('.debug').textContent()??'';if(Number(result.match(/partículas (\d+)/)?.[1]??0)>=200)break;await page.waitForTimeout(100);}
const parsed=Number(result.match(/(\d+) fps/)?.[1]??0), alive=Number(result.match(/partículas (\d+)/)?.[1]??0);
console.log(`Mock headless: ${parsed} rendered fps; ${alive} live particles; ${result}`);
console.log('Headless software WebGL is not a hardware performance benchmark.'); await browser.close();
if(alive<200)process.exitCode=1;
