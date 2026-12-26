/* Display only. Acquisition and servo control stay in the existing recorder. */
(() => {
  const el=id=>document.getElementById(id);
  let data=null,chosen='',pending=false,lastKey='',lastRequest=0,currentState=null,showAll=false,currentSelection=0;
  function clearPlots(message){
    data=null;el('processingExport').disabled=true;
    for(const id of ['processingFull','processingCrop','processingFiltered','processingAllFour']){
      const c=context(el(id));c.ctx.fillStyle='#60767c';c.ctx.font='13px -apple-system,sans-serif';
      c.ctx.fillText(message,58,70);
    }
  }
  function finitePoints(points){return (points||[]).filter(p=>p&&Number.isFinite(p[0])&&Number.isFinite(p[1]));}
  function context(canvas){
    const width=canvas.clientWidth,height=canvas.clientHeight,dpr=devicePixelRatio||1;
    canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
    const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.fillStyle='white';ctx.fillRect(0,0,width,height);
    return {ctx,width,height};
  }
  function axes(ctx,box,points,options={}){
    const {x,y,w,h}=box,left=x+58,right=x+w-18,top=y+27,bottom=y+h-38;
    const vals=finitePoints(points),xmin=options.xmin??0,xmax=options.xmax??1;
    let ymin=options.ymin,ymax=options.ymax;
    if(ymin===undefined){ymin=vals.length?Math.min(...vals.map(p=>p[1])):0;ymax=vals.length?Math.max(...vals.map(p=>p[1])):1;const pad=Math.max(1,(ymax-ymin)*.08);ymin-=pad;ymax+=pad;}
    const xp=t=>left+(t-xmin)/(xmax-xmin)*(right-left),yp=v=>bottom-(v-ymin)/(ymax-ymin)*(bottom-top);
    ctx.font='12px -apple-system,sans-serif';ctx.fillStyle='#52666c';ctx.textAlign='left';
    ctx.fillText(options.title||'',left,y+14);
    if(options.highlight){ctx.fillStyle='#9ecfca66';ctx.fillRect(xp(options.highlight[0]),top,xp(options.highlight[1])-xp(options.highlight[0]),bottom-top);}
    for(let j=0;j<=4;j++){
      const xx=left+j*(right-left)/4,yy=top+j*(bottom-top)/4;
      ctx.strokeStyle='#e3ebeb';ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(right,yy);ctx.stroke();
      ctx.fillStyle='#52666c';ctx.textAlign='right';ctx.fillText((ymax-j*(ymax-ymin)/4).toFixed(Math.abs(ymax-ymin)<8?1:0),left-7,yy+4);
      ctx.textAlign=j===0?'left':j===4?'right':'center';ctx.fillText((xmin+j*(xmax-xmin)/4).toFixed(0),xx,bottom+18);
    }
    ctx.textAlign='right';ctx.fillText(options.xlabel||'Time after 0° command (ms)',right,y+h-2);ctx.textAlign='left';
    ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
    if(options.referencePoints){
      ctx.strokeStyle='#8d999e';ctx.lineWidth=.75;ctx.globalAlpha=.65;ctx.beginPath();let firstRef=true;
      for(const p of options.referencePoints){if(!p){firstRef=true;continue;}if(firstRef){ctx.moveTo(xp(p[0]),yp(p[1]));firstRef=false;}else ctx.lineTo(xp(p[0]),yp(p[1]));}ctx.stroke();ctx.globalAlpha=1;
    }
    ctx.strokeStyle=options.colour||'#176b70';ctx.lineWidth=.9;ctx.beginPath();let first=true;
    for(const p of points||[]){if(!p){first=true;continue;}if(first){ctx.moveTo(xp(p[0]),yp(p[1]));first=false;}else ctx.lineTo(xp(p[0]),yp(p[1]));}ctx.stroke();
    for(const marker of options.markers||[]){ctx.strokeStyle=marker.colour;ctx.beginPath();ctx.moveTo(xp(marker.t),top);ctx.lineTo(xp(marker.t),bottom);ctx.stroke();}
    ctx.restore();ctx.strokeStyle='#b9c8cc';ctx.strokeRect(left,top,right-left,bottom-top);
  }
  function limits(){
    let peak=1.5;
    for(const p of data.crop.points)peak=Math.max(peak,Math.abs(p[1]));
    for(const item of Object.values(data.filtered))for(const p of item.points)peak=Math.max(peak,Math.abs(p[1]));
    if(data.reference)for(const item of Object.values(data.reference.filtered))for(const p of item.points)peak=Math.max(peak,Math.abs(p[1]));
    return peak*1.1;
  }
  function draw(){
    if(!data?.available)return;
    const f=data.filters.find(f=>f.key===chosen)||data.filters.find(f=>f.key===data.default_filter)||data.filters[0];chosen=f.key;
    const peak=limits(),full=data.full_cycle;
    const overlay=el('processingBroad').checked&&data.reference;
    const band=data.passband_hz.map(v=>v.toLocaleString()).join('–');
    el('processingBand').textContent=`Current passband: ${band} Hz. ${data.tuning_note||''}`;
    el('processingBroad').disabled=!data.reference;
    let c=context(el('processingFull'));
    axes(c.ctx,{x:0,y:0,w:c.width,h:c.height},full.points,{xmin:0,xmax:Math.max(2250,full.duration_ms),
      title:'Original ADC code · highlighted region is the selected window',xlabel:'Time after 90° command (ms)',highlight:full.crop_ms_after_A,
      markers:[{t:full.B_ms,colour:'#b16c34'}],colour:'#3c6475'});
    c=context(el('processingCrop'));
    axes(c.ctx,{x:0,y:0,w:c.width,h:c.height},data.crop.points,{xmin:80,xmax:200,ymin:-peak,ymax:peak,title:'ADC counts about baseline',colour:'#176b70'});
    c=context(el('processingFiltered'));
    axes(c.ctx,{x:0,y:0,w:c.width,h:c.height},data.filtered[f.key].points,{xmin:80,xmax:200,ymin:-peak,ymax:peak,title:'Filtered ADC counts · '+f.title,colour:'#a85c38',referencePoints:overlay?data.reference.filtered[f.key].points:null});
    el('processingResultTitle').textContent='3. '+f.title+' — filtered cropped signal';
    const delay=f.family==='FIR'?`${f.taps} taps; ${f.linear_phase_delay_ms.toFixed(2)} ms constant delay`:`${f.sos_sections} biquad sections; phase delay varies with frequency`;
    const tailNote=full.complete?'':data.recording?'The full-cycle row is still accumulating.':'The recording ended before this cycle’s full idle tail.';
    el('processingMethod').textContent=`${delay}. Cropped and filtered plots share the same amplitude scale. Each filter starts from zero state after cropping and DC removal. ${tailNote}`;
    const before=data.reference?.filtered[f.key]?.AC_RMS_codes;
    el('processingLevels').textContent=`Overall signal level (RMS, ADC counts): input ${data.input_AC_RMS_codes.toFixed(3)}${before!==undefined?`; previous broad setting ${before.toFixed(3)}`:''}; current filter ${data.filtered[f.key].AC_RMS_codes.toFixed(3)}. ${overlay?'Grey: previous broad output; colour: current output. ':''}A smaller overall level alone does not measure noise removal.`;
    if(showAll){c=context(el('processingAllFour'));for(let j=0;j<data.filters.length;j++){
      const item=data.filters[j],w=c.width/2,h=c.height/2;
      axes(c.ctx,{x:(j%2)*w,y:Math.floor(j/2)*h,w,h},data.filtered[item.key].points,
        {xmin:80,xmax:200,ymin:-peak,ymax:peak,title:item.title,colour:['#176b70','#327ba6','#a85c38','#805f9e'][j],referencePoints:overlay?data.reference.filtered[item.key].points:null});
    }}
  }
  function populate(){
    const select=el('processingFilter');
    if(select.options.length!==data.filters.length||!data.filters.some(f=>f.key===select.value)){
      select.replaceChildren();for(const f of data.filters)select.add(new Option(f.title+(f.key===data.default_filter?' (default)':''),f.key));
      chosen=data.default_filter;select.value=chosen;
    }else{chosen=select.value;}
  }
  el('processingFilter').onchange=()=>{chosen=el('processingFilter').value;draw();};
  el('processingBroad').onchange=draw;
  el('processingCompare').onclick=()=>{showAll=!showAll;el('processingAllFour').hidden=!showAll;el('processingCompare').textContent=showAll?'Hide four-filter comparison':'Compare all four';draw();};
  window.addEventListener('resize',draw);
  window.refreshHitProcessing=async(state,cycle)=>{
    currentState=state;currentSelection=cycle;const run=state.run;
    if(data&&(data.run!==run?.name||(cycle&&data.cycle!==cycle)))clearPlots('Waiting for this recording and hit window…');
    el('processingExport').disabled=!data?.available||!run||run.state==='recording'||state.processing;
    if(!run){el('processingStatus').textContent='Start a run or load a saved recording.';clearPlots('Waiting for a recording…');return;}
    const key=run.name+':'+cycle+':'+run.received+':'+run.state;
    if(pending||key===lastKey||(run.state==='recording'&&performance.now()-lastRequest<900))return;
    pending=true;lastRequest=performance.now();
    try{
      const response=await api('/api/hit-processing?cycle='+cycle);
      if(currentState?.run?.name!==run.name||currentSelection!==cycle)return;
      lastKey=key;
      if(!response.available){el('processingStatus').textContent=response.message;clearPlots('No complete valid window is available for this selection.');return;}
      data=response;populate();draw();
      const stateText=data.recording?'live preview — recording checks pending':data.checks_pending?'saving and checking':'saved recording';
      el('processingStatus').textContent=`Hit ${data.cycle} · ${stateText} · ${data.crop.sample_count.toLocaleString()} original samples in the cropped window${data.simulated?' · SIMULATED DATA':''}.`;
      el('processingExport').disabled=run.state==='recording'||state.processing;
    }catch(e){el('processingStatus').textContent='Processing view: '+e.message+'. The raw recorder is independent of this view.';}
    finally{pending=false;}
  };
  el('processingExport').onclick=async()=>{
    if(!data?.available)return;
    el('processingExport').disabled=true;el('processingExportStatus').textContent='Saving filtered values and actual three-row figures…';
    try{
      const reply=await api('/api/export-processing',{cycle:data.cycle});
      el('processingExportStatus').textContent=`Saved ${reply.processed_windows} processed windows and two three-row figures in this run folder.`;
      showImages(reply.plots,`Actual crop/filter figures — hit ${reply.cycle}`);
    }catch(e){el('processingExportStatus').textContent=e.message;}
    finally{el('processingExport').disabled=!currentState?.run||currentState.run.state==='recording';}
  };
})();
