const { mkdtempSync, mkdirSync, writeFileSync, rmSync } = require("node:fs");
const { tmpdir } = require("node:os");
const { join } = require("node:path");
const { createServer } = require("node:http");
const { randomUUID } = require("node:crypto");
const [rootRepo, out, mode] = process.argv.slice(2);
const { _electron, expect } = require(join(rootRepo, "agent/desktop/node_modules/@playwright/test"));
const root = mkdtempSync(join(tmpdir(), "exp-visual-fixture-"));
const desktop = join(rootRepo, "agent/desktop");
const data = join(root, "profile");
const repo = (project) => join(root, "projects", project);
const groups = [
  ["field-notes", "Refine the search ranking"],
  ["field-notes", "Add keyboard navigation"],
  ["atlas-web", "Update the landing page"],
  ["field-notes", "Review empty search states"],
  ["atlas-web", "Improve mobile spacing"]
];
const modelData = [
 ["experiential-large-model",true,true,256000], ["deepseek-v4:free",true,false,128000],
 ["qwen3-coder:free",true,false,262144], ["claude-sonnet-4-6",true,true,200000],
 ["gpt-5.2",true,true,400000], ["deepseek-v4",true,false,128000], ["qwen3-coder",false,false,262144],
 ["gemini-2.5-pro",true,true,1048576]
].map(([id,reasoning,vision,context_window_tokens])=>({id,object:"model",supports_image_input:vision,supports_reasoning:reasoning,context_window_tokens}));
const gateway=createServer((req,res)=>{res.writeHead(req.url==="/v1/models"?200:404,{"content-type":"application/json"});res.end(JSON.stringify({object:"list",data:modelData}));});
(async()=>{let app;
 try{
  await new Promise(r=>gateway.listen(0,"127.0.0.1",r));
  const baseUrl="http://127.0.0.1:"+gateway.address().port+"/v1";
  const index=groups.map(([name,title],i)=>{
    const workspace=repo(name),id=randomUUID();mkdirSync(workspace,{recursive:true});
    const dir=join(data,"conversations",id,"runs");mkdirSync(dir,{recursive:true});
    const runs=[];
    if(i===0){
      const run=randomUUID();runs.push(run);const folder=join(dir,run);mkdirSync(folder);
      const items=[{type:"user_message",text:"How should we rank results when someone searches their field notes?"},
        {type:"text",delta:"Start with exact title matches, then rank matches in the note body. When two notes have the same score, show the most recently edited one first.\n\n### Next steps\n\n1. Give title matches a higher weight.\n2. Add a fixture for a query that matches two notes.\n3. Test the ordering with and without an exact title match."},
        {type:"files",files:[{path:"src/search.ts",size:820},{path:"tests/search.test.ts",size:1042}]},
        {type:"run_end",status:"complete",turns:1,costUsd:0,durationMs:1250}];
      writeFileSync(join(folder,"events.jsonl"),items.map((v,j)=>JSON.stringify({seq:j+1,ts:1700000000000+j,...v})).join("\n")+"\n");
    }
    return {id,title,workspace,updatedAt:1700000000000-i,runs};
  });
  writeFileSync(join(data,"conversations","index.json"),JSON.stringify(index));
  app=await _electron.launch({args:[desktop],chromiumSandbox:true,env:{PATH:process.env.PATH,DISPLAY:process.env.DISPLAY,XAUTHORITY:process.env.XAUTHORITY,HOME:root,TMPDIR:root,EXP_CODE_HOME:join(root,"config"),EXP_CODE_DESKTOP_DATA:data,EXP_CODE_DESKTOP_GATEWAY_URL:baseUrl}});
  const page=await app.firstWindow();
  await expect(page.getByRole("button",{name:"Sign in",exact:true})).toBeEnabled();
  await app.evaluate(({safeStorage,BrowserWindow},url)=>{
    safeStorage.isEncryptionAvailable=()=>true;
    safeStorage.getSelectedStorageBackend=()=>"gnome_libsecret";
    safeStorage.decryptString=()=>JSON.stringify({hostedKey:"xpl_screenshot_fixture",keyName:"sample",accountEmail:"jordan@example.test",savedAt:new Date().toISOString(),baseUrl:url});
    BrowserWindow.getAllWindows()[0].setContentSize(1220,790);
  },baseUrl);
  writeFileSync(join(data,"login.enc"),"sample");
  await page.getByRole("button",{name:"Refresh connection",exact:true}).click();
  await expect(page.getByText("Remote gateway connected",{exact:true})).toBeVisible();
  await expect(page.getByRole("heading",{name:"Next steps"})).toBeVisible();
  await page.evaluate(()=>document.fonts.ready);
  const shot=async(name)=>page.screenshot({path:join(out,name+".png"),animations:"disabled"});
  if(mode==="baseline"){
    await shot("projects-before");
    const model=page.getByLabel("Model",{exact:true});await model.focus();
    await shot("models-before");
  } else if(mode==="projects"){
    await shot("projects-after");await shot("archive-before");
  } else if(mode==="temporary"){
    await page.getByRole("button",{name:"New chat",exact:true}).click();
    const list=page.getByRole("list",{name:"Chats without a project"});
    await expect(list.getByRole("button",{name:"New conversation",exact:true})).toBeVisible();
    await expect(page.getByText("Temporary folder",{exact:true})).toBeVisible();
    await page.mouse.move(700,560);
    await shot("temporary-after");
  } else if(mode==="combined"){
    await shot("desktop-overview");
  } else if(mode==="archive" || mode==="prior"){
    const source=page.getByRole("button",{name:"Add keyboard navigation",exact:true});
    const rect=await source.boundingBox();
    await page.mouse.move(rect.x+35,rect.y+rect.height/2);await page.mouse.down();
    await page.mouse.move(rect.x+45,rect.y+rect.height/2+8,{steps:4});
    const archive=page.getByRole("button",{name:"Archive",exact:true});await expect(archive).toBeVisible();
    const dest=await archive.boundingBox();await page.mouse.move(dest.x+dest.width/2,dest.y+dest.height/2,{steps:12});
    if(mode==="archive") await shot("archive-after");
    await page.mouse.up();
    await expect(source).toHaveCount(0);
    if(mode==="prior"){
      await page.getByRole("button",{name:/Archived/}).click();
      await expect(page.getByRole("list",{name:"Archived conversations"})).toBeVisible();
      await page.mouse.move(650,535);
      await shot("settings-before");
    } else {
    await page.mouse.move(650,535);
    await shot("after-archive-sidebar");
    await page.getByRole("button",{name:"jordan@example.test",exact:true}).click();
    await expect(page.getByRole("menuitem",{name:"Settings"})).toBeVisible();
    await shot("account-menu");
    await page.getByRole("menuitem",{name:"Settings"}).click();
    await expect(page.getByRole("list",{name:"Archived conversations"}).getByText("Add keyboard navigation")).toBeVisible();
    await shot("archive-result");
    }
  } else if(mode==="models"){
    await page.getByRole("button",{name:/Choose model/}).click();
    await shot("models-after");
    await page.getByRole("combobox",{name:"Search models"}).fill("qwen");await shot("models-search");
  }
 } finally {await app?.close();gateway.closeAllConnections();await new Promise(r=>gateway.close(r));rmSync(root,{recursive:true,force:true});}
})().catch(e=>{console.error(e);process.exitCode=1});
