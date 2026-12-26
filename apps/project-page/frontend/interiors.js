(() => {
  const rooms = [
    ['coast', 'Coastal lounge', '海滨客厅', 35, 'Side table', '白色边几', '0.34',
      'Follow the glass tabletop and its branching base across the rug. A side view reveals how the pieces meet.', '沿地毯边缘观察玻璃茶几和树枝形底座。换到侧面，能看到桌面与底座的连接位置。',
      'Rebuild the lounge with its full-height windows, cabinet, sofas, chair, ottoman and tables. Match the light upholstery, bright cushions and soft daylight.'],
    ['cabin', 'Cabin dining', '木屋餐厅', 60, 'Balcony door frame', '阳台门框', '2.215',
      'Start at the coffee cups, then look past the table to the balcony. The open doorway gives the room its depth.', '从桌上的咖啡杯看向阳台。对照四版渲染，观察桌椅间距、门外景深和室内外光线。',
      'Rebuild the timber dining room with its windows, balcony door, radiator, lamps, cloth-covered table, chairs and tableware. Match the wood, fabric and mix of warm light and daylight.'],
    ['piano', 'Piano lounge', '钢琴客厅', 50, 'Upright piano', '立式钢琴', '1.29',
      'Look through the curtains beyond the piano. A second room has to line up with the doorway from more than one angle.', '从钢琴旁的门洞望向后方餐室。换个机位，看看前厅的沙发、门框和后方餐桌如何相互遮挡。',
      'Rebuild both connected rooms with beams, stone fireplace, curtains, piano, sofa, chair, tables, lamps, shelves, radio and dining furniture. Match the wood, stone, fabrics and contrast between the warm foreground and daylight beyond.'],
    ['bar', 'Wooden bar', '木质酒吧', 51, 'Bar counter', '吧台台面', '1.08',
      'Trace the stools along the counter toward the exit. Compare their spacing and the reflections in the glassware.', '沿吧台的一排高脚凳看向尽头的玻璃门。留意凳子之间的距离，以及近处杯瓶的反光。',
      'Rebuild the wood bar, row of stools, shelves, bottles, coffee machine, pendant lamps, ceiling fan, EXIT sign, paneling, pictures and glass door. Match the polished wood, reflective glass and warm lighting.'],
    ['sunroom', 'Sunroom', '阳光花房', 30, 'Green door frame', '浅绿门框', '2.302',
      'Compare the two arched windows, then move around the chairs to inspect the floor pattern behind the table.', '先对照两面拱窗的窗格，再从其他机位看围绕圆桌的六把椅子，以及桌后露出的马赛克地砖。',
      'Rebuild the sunroom with two arched windows, sheer curtains, tiled walls, green door, mosaic floor, palm, lace-covered table, armchairs and ornaments. Match the ceramic, fabric, wood and diffuse daylight.']
  ];
  const briefs = [
    "请根据参考图重建一个可编辑的完整静态 3D 客厅。尽量保持图中可见的房间结构、落地窗、高柜、沙发、扶手椅、脚凳、茶几及装饰摆件的相对位置、朝向和尺度关系，并重现主要材质、颜色与明亮自然光照氛围。请提供可从不同视角查看的 3D 场景和与参考图对应机位的渲染图；不要只用单张图片或平面卡片冒充三维场景。图中不可见的区域可作合理补全，无需猜测唯一答案。",
    "请根据参考图重建一个可编辑的完整静态 3D 餐厅。尽量保持图中可见的木墙木顶结构、窗户、阳台门、暖气片、吊灯、铺布圆桌、餐椅、墙角扶手椅及桌面器皿的相对位置、朝向和尺度关系，并重现木质纹理、织物材质与暖光日光混合氛围。请提供可从不同视角查看的 3D 场景和与参考图对应机位的渲染图；不要只用单张图片或平面卡片冒充三维场景。图中不可见的区域可作合理补全，无需猜测唯一答案。",
    "请根据参考图重建一个可编辑的完整静态 3D 双进深客厅。尽量保持图中可见的天花木梁、石砌壁炉、门洞帷幔、立式钢琴、沙发、扶手椅、茶几、台灯、书柜、收音机以及后景餐室桌椅的相对位置、朝向和尺度关系，并重现木质、石材、织物材质与前后景冷暖光照层次。请提供可从不同视角查看的 3D 场景和与参考图对应机位的渲染图；不要只用单张图片或平面卡片冒充三维场景。图中不可见的区域可作合理补全，无需猜测唯一答案。",
    "请根据参考图重建一个可编辑的完整静态 3D 酒吧走廊。尽量保持图中可见的长吧台、一排高脚吧凳、背柜酒架、酒瓶、咖啡机、吊灯、吊扇、发光 EXIT 标识、走廊护墙板、装裱挂画及尽头玻璃门的相对位置、朝向和尺度关系，并重现亮面木材、玻璃反光与室内暖光氛围。请提供可从不同视角查看的 3D 场景和与参考图对应机位的渲染图；不要只用单张图片或平面卡片冒充三维场景。图中不可见的区域可作合理补全，无需猜测唯一答案。",
    "请根据参考图重建一个可编辑的完整静态 3D 阳光花房。尽量保持图中可见的双拱形格栅窗、白纱窗帘、半高方砖护墙、右侧木门、马赛克地砖、大型盆栽、铺蕾丝布圆茶几、围合扶手椅及桌面摆件的相对位置、朝向和尺度关系，并重现瓷砖、织物、木框材质与明亮柔和的自然日光氛围。请提供可从不同视角查看的 3D 场景和与参考图对应机位的渲染图；不要只用单张图片或平面卡片冒充三维场景。图中不可见的区域可作合理补全，无需猜测唯一答案。"
];
  const $ = s => document.querySelector(s);
  const all = s => [...document.querySelectorAll(s)];
  const zh = () => document.documentElement.lang.startsWith('zh');
  const t = (en, cn) => zh() ? cn : en;
  const labels = {
    expand:['Enlarge','放大对比'], ref:['Reference','参考图'], final:['Reconstruction','重建结果'],
    cases:['Code to 3D  /  Scene studies','Code to 3D  /  场景重建'], brief:['Read the brief','展开题面'],
    files:['The training sample contains Blender Python code and a GLB mesh. The images show renders of the scene.', '训练样本保存为 Blender Python 脚本和 GLB 网格。这里展示的是场景渲染图。'],
    versions:['Four iterations','四版迭代'], views:['Nine viewpoints','九个机位'], replay:['Play','播放'],
    history:['Camera poses and single-object comparisons','查看相机分布与单物体视角对比'],
    repairs:['View the two object repair examples','查看两个物体修复案例'],
    setup:['Agent setup','智能体配置'],
    agent:['Our agent uses a customized harness based on pi to write and run Blender scripts. We use the resulting scenes to prepare examples for agentic supervised fine-tuning.', '我们在 pi 的基础上改造了智能体运行框架，让智能体编写并执行 Blender 脚本。DataEvolver 用这些场景制作智能体监督微调样本。'],
    loop:['How the two loops work ↓','双环怎样迭代数据 ↓']
  };
  let current = 2, mode = 'versions', frame = 0, timer;
  const num = i => String(i+1).padStart(2,'0');
  const name = i => rooms[i][zh()?2:1];
  const url = (i,file) => 'images/interiors/'+rooms[i][0]+'/'+file+'.webp';
  const range = $('.room-view input'), view = $('.room-view');
  function wipe() {
    view.style.setProperty('--split',range.value+'%');
    view.style.setProperty('--src',Math.min(1,Math.max(0,(range.value-12)/12)));
    view.style.setProperty('--gt',Math.min(1,Math.max(0,(88-range.value)/12)));
    range.setAttribute('aria-valuetext',t('Reference','参考图')+' '+range.value+'%');
  }
  range.oninput = wipe;
  const pop = document.createElement('dialog');
  pop.className='room-dialog';
  document.body.append(pop);
  pop.innerHTML='<div class="room-title"><strong></strong><button class="room-close">×</button></div><div class="room-film"></div><div class="room-transport"><button data-back>←</button><button data-play></button><button data-next>→</button></div>';
  const film = $('.room-film');
  const comparing = () => pop.open && film.contains(view);
  function stop() { clearInterval(timer); timer=null; }
  function dismiss() {
    stop();
    if(film.contains(view)) $('#showroom').insertBefore(view,$('#roomChoices'));
    film.replaceChildren();
    document.documentElement.classList.remove('in-room');
  }
  pop.onclose=dismiss;
  $('.room-close').onclick=()=>pop.close();
  pop.addEventListener('click',e=>{if(e.target===pop)pop.close()});
  function openViewer(compare) {
    pop.classList.toggle('comparing',compare);
    film.replaceChildren(compare?view:new Image());
    document.documentElement.classList.add('in-room');
    pop.showModal();
    syncFilm();
    if(compare)range.focus({preventScroll:true});
  }
  $('.enlarge').onclick=()=>openViewer(true);
  const cams=['high1','high2','high3','med1','med2','med3','low1','low2','low3'];
  const isSteps=()=>mode==='versions';
  const files=()=>isSteps()?['v1','v2','v3','v4']:cams;
  function caption(i) {
    if(!isSteps())return t('View ','机位 ')+num(i)+' / 09';
    return 'V'+(i+1)+' · '+(i<2?t('Inner loop','训练前 · 内环'):i===2?t('After training feedback','训练反馈后 · 内环'):t('Final sample','最终样本'));
  }
  function syncFilm(){
    const title=name(current)+'  /  '+(comparing()?t('Drag to compare','拖动对比'):caption(frame));
    $('.room-dialog strong').textContent=title;
    pop.setAttribute('aria-label',title);
    if(!comparing()){
      const img=film.firstElementChild;
      img.src=url(current,files()[frame]);img.alt=title;
      $('[data-play]').textContent=timer?t('Ⅱ  Pause','Ⅱ  暂停'):t('▶  Play','▶  播放');
    }
  }
  function advance(n){
    stop();
    if(comparing())choose(current+n);
    else frame=(frame+n+files().length)%files().length;
    syncFilm();
  }
  $('[data-next]').onclick=()=>advance(1);
  $('[data-back]').onclick=()=>advance(-1);
  function play(){
    if(timer)stop();
    else {
      if(frame===files().length-1)frame=0;
      timer=setInterval(()=>{
        frame++;
        if(frame===files().length-1)stop();
        syncFilm();
      },1650);
    }
    syncFilm();
  }
  $('[data-play]').onclick=play;
  $('#runShow').onclick=()=>{frame=0;openViewer(false);play()};
  pop.addEventListener('keydown',e=>{
    if(!comparing() && ['ArrowRight','ArrowLeft'].includes(e.key)){
      e.preventDefault();advance(e.key==='ArrowRight'?1:-1);
    }
  });
  function proofs(){
    const steps=isSteps();
    all('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===mode));
    $('#plates').classList.toggle('angles',!steps);
    $('#plates').replaceChildren(...files().map((f,i)=>{
      const b=document.createElement('button');
      b.innerHTML='<img loading="lazy" width="1920" height="1080" alt=""><span></span>';
      b.firstChild.src=url(current,f);
      b.lastChild.textContent=steps?'V'+(i+1)+(i===3?' · GT':''):num(i);
      b.setAttribute('aria-label',name(current)+' · '+caption(i));
      b.onclick=()=>{frame=i;openViewer(false)};
      return b;
    }));
    $('#stageCopy').textContent=steps?
      t('V1 and V2 refine the sample before training. After one training round, model feedback guides another pass through the inner loop, producing V3 and the final V4.',
        'V1、V2 来自训练前的内环。模型训练一轮后，外环根据反馈调整数据，再交给内环修订，得到 V3 和最终样本 V4。'):
      t('Nine renders of V4. From top to bottom, each row shares less of the reference view. Select an image for a closer look.',
        '九张图都来自最终场景 V4。从上到下，每排机位与参考图的可见区域重合得越来越少。点击任一机位可放大查看。');
  }
  function choose(n) {
    current=(n+rooms.length)%rooms.length;
    const r=rooms[current];
    const label=name(current);
    $('#casePick').value=current;
    $('#roomName').textContent=$('#taskTitle').textContent=label;
    $('#roomIndex').textContent=num(current)+' / 05';
    $('#sceneCount').textContent=num(current)+' / 05';
    $('#taskBrief').textContent=r[zh()?8:7];
    $('#prompt p').textContent=zh()?briefs[current]:r[9]+' Deliver an editable static 3D scene and a render from the reference camera. Use real geometry and complete unseen areas plausibly.';
    $('.room-facts').innerHTML='<div><dt>'+t('Scene objects','独立物体')+'</dt><dd>'+r[3]+'</dd></div><div><dt>'+r[zh()?5:4]+t(' height','高度')+'</dt><dd>'+r[6]+' m</dd></div><div><dt>'+t('Renderer','渲染器')+'</dt><dd>Cycles</dd></div>';
    all('#roomChoices button').forEach((b,i)=>b.setAttribute('aria-pressed',current===i));
    for(const [el,f,key] of [['.target','v4','final'],['.given','ref','ref']]){
      $(el).src=url(current,f);$(el).alt=label+' · '+t(...labels[key]);
    }
    range.value=45;wipe();proofs();
  }
  function localize(){
    all('[data-local]').forEach(el=>el.textContent=t(...labels[el.dataset.local]));
    range.setAttribute('aria-label',t('Drag to compare reference and reconstruction','拖动对比参考图与重建结果'));
    $('#casePick').setAttribute('aria-label',t('Scene','选择场景'));
    $('.room-close').setAttribute('aria-label',t('Close','关闭'));
    all('[data-move="-1"],[data-back]').forEach(b=>b.setAttribute('aria-label',t('Previous','上一个')));
    all('[data-move="1"],[data-next]').forEach(b=>b.setAttribute('aria-label',t('Next','下一个')));
    $('#roomChoices').replaceChildren(...rooms.map((r,i)=>{
      const b=document.createElement('button');
      b.innerHTML='<img width="384" height="216" src="'+url(i,'thumb')+'" alt=""><span>'+name(i)+'</span>';
      b.onclick=()=>choose(i);return b;
    }));
    $('#casePick').replaceChildren(...rooms.map((r,i)=>new Option(name(i),i)));
    choose(current);
    const traces=$('.nav-traces a');
    traces.href='traces/'+(location.protocol==='file:'?'index.html':'')+'?lang='+t('en','zh');
    traces.textContent=t('Traces','过程演示');
  }
  all('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;proofs()});
  all('[data-move]').forEach(b=>b.onclick=()=>choose(current+Number(b.dataset.move)));
  $('#casePick').onchange=e=>choose(Number(e.target.value));
  function openArchive(){
    const target=document.getElementById(location.hash.slice(1));
    const archive=target?.closest('.archive-demo');
    if(archive&&!archive.open){archive.open=true;target.scrollIntoView()}
  }
  window.addEventListener('hashchange',openArchive);
  new MutationObserver(localize).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
  localize();openArchive();
})();
