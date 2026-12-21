/* claude-dev-design — Classic UMD/Global Runtime (works on both file:// and HTTP) */
(function (global) {
  "use strict";
/**
 * claude-dev-design — Authentic 16x16 Animated Pixelgram SVG Engine
 *
 * Includes all 21 authentic multi-frame 12fps Pixelgrams extracted from https://claude.dev/
 * (Update, Chip, Eye, Checklist, Bug, Checkmark, Steps, Beaker, Glasses, Mailbox,
 *  Network, Puzzle, Gear, PiggyBank, Hourglass, Meter, Compass, Document, Toolbox,
 *  Terminal, Stopwatch), plus both native 20x20 hex and custom 16x16 ASCII compilers.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

/** Compile a 16x16 ASCII matrix (array of 16 strings using "#" for lit pixels). */
function compileAsciiFrame(rows) {
  let d = "";
  for (let y = 0; y < rows.length; y++) {
    const row = rows[y];
    for (let x = 0; x < row.length; x++) {
      if (row[x] !== "#") continue;
      const start = x;
      while (x + 1 < row.length && row[x + 1] === "#") x++;
      const w = x + 1 - start;
      d += `M${start} ${y}h${w}v1h-${w}z`;
    }
  }
  return d;
}

/** Exact claude.dev 20x20 hex-grid compiler (100 hex chars -> viewBox="0 0 16 16"). */
function compileHexFrame(hex100) {
  let d = "";
  for (let y = 0; y < 20; y++) {
    const bits = parseInt(hex100.slice(5 * y, 5 * y + 5), 16);
    const on = (x) => (bits >> (19 - x)) & 1;
    for (let x = 0; x < 20; x++) {
      if (!on(x)) continue;
      const start = x;
      while (x + 1 < 20 && on(x + 1)) x++;
      const w = x + 1 - start;
      d += `M${start - 2} ${y - 2}h${w}v1h-${w}z`;
    }
  }
  return d;
}

function compileFrame(frame) {
  if (Array.isArray(frame)) return compileAsciiFrame(frame);
  if (typeof frame === "string" && frame.length === 100 && /^[0-9a-fA-F]+$/.test(frame)) {
    return compileHexFrame(frame);
  }
  return String(frame);
}

/** Create a crisp 16x16 Pixelgram <svg> element showing frame 0. */
function createPixelgramSVG(art, className = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", className ? `pxg ${className}` : "pxg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("shape-rendering", "crispEdges");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", compileFrame(art.frames[0]));
  svg.append(path);
  return svg;
}

/**
 * Animate an existing Pixelgram SVG with claude.dev's exact rhythm:
 * steps through art.seq at art.fps (12fps), pauses 2500ms at seq[0],
 * and auto-pauses offscreen / hidden tab / reduced-motion.
 */
function animatePixelgram(svgEl, art, signal, { restMs = 2500 } = {}) {
  const path = svgEl.querySelector("path");
  const seq = art.seq || art.frames.map((_, i) => i);
  if (!path || seq.length < 2 || signal?.aborted) return;

  const cache = new Map();
  const draw = (idx) => {
    let d = cache.get(idx);
    if (d === undefined) {
      d = compileFrame(art.frames[idx]);
      cache.set(idx, d);
    }
    path.setAttribute("d", d);
  };

  const stepMs = 1000 / (art.fps || 12);
  const reducedMq = matchMedia("(prefers-reduced-motion: reduce)");
  let timer;
  let visible = false;

  const stopToRest = () => {
    clearTimeout(timer);
    timer = undefined;
    draw(seq[0]);
  };

  const tick = (pos) => {
    if (!svgEl.isConnected) return cleanup();
    const atEnd = pos === seq.length;
    draw(seq[atEnd ? 0 : pos]);
    timer = setTimeout(tick, atEnd ? restMs : stepMs, atEnd ? 1 : pos + 1);
  };

  const sync = () => {
    if (!svgEl.isConnected) return cleanup();
    const shouldRun = visible && !document.hidden && !reducedMq.matches;
    if (shouldRun && timer === undefined) tick(0);
    else if (!shouldRun && timer !== undefined) stopToRest();
  };

  const io = new IntersectionObserver((entries) => {
    visible = entries[entries.length - 1].isIntersecting;
    sync();
  });

  const localAc = new AbortController();
  const cleanup = () => {
    localAc.abort();
    io.disconnect();
    stopToRest();
  };

  io.observe(svgEl);
  signal?.addEventListener("abort", cleanup, { signal: localAc.signal });
  document.addEventListener("visibilitychange", sync, { signal: localAc.signal });
  reducedMq.addEventListener("change", sync, { signal: localAc.signal });
}

/** Wire hover + focus-visible row Pixelgram animation & container-query title marquee. */
function wireRowPixelgrams(container, getArtForRow, signal) {
  let rowAc = new AbortController();
  let activeRow = null;
  let hoveredRow = null;
  let focusedRow = null;

  const measureMarquee = (row) => {
    const run = row?.querySelector(".p-run");
    const parent = run?.parentElement;
    if (!run || !parent) return;
    const overflow = run.offsetWidth - parent.clientWidth;
    run.style.setProperty("--run", `${Math.max(1.5, overflow / 60)}s`);
  };

  const activate = (row) => {
    if (row === activeRow) return;
    rowAc.abort();
    activeRow = row;
    const svg = row?.querySelector("svg.row-pxg");
    const art = row ? getArtForRow(row) : null;
    if (svg && art) {
      rowAc = new AbortController();
      animatePixelgram(svg, art, rowAc.signal, { restMs: 1400 });
    }
  };

  const onHover = (row) => {
    if (row !== hoveredRow) measureMarquee(row);
    hoveredRow = row;
    activate(hoveredRow ?? focusedRow);
  };

  const onFocus = (row) => {
    if (row !== focusedRow) measureMarquee(row);
    focusedRow = row;
    activate(hoveredRow ?? focusedRow);
  };

  container.addEventListener("mouseover", (e) => onHover(e.target.closest(".post:not(.feat)")), { signal });
  container.addEventListener("mouseleave", () => onHover(null), { signal });
  container.addEventListener("focusin", (e) => onFocus(e.target.closest(".post:not(.feat)")), { signal });
  container.addEventListener("focusout", () => onFocus(null), { signal });
  signal?.addEventListener("abort", () => rowAc.abort());
}

/** All 21 authentic multi-frame 12fps Pixelgrams extracted from https://claude.dev/ */
const PIXELGRAMS = {
  "Update": {
    "fps": 12,
    "frames": [
      "0000000000000000000001f00060c00802008020000f800070080201c0003e0000802008020060c001f00000000000000000",
      "0000000000000000000000f000e0c0060200a0201001010010100101001010010080a0080c0060e001e00000000000000000",
      "00000000000000000000070000304005020080201001010010100101001010010080200814004180001c0000000000000000",
      "000000000000000010000180007c00098000900010010100101001010010100100012000320007c000300001000000000000",
      "0000000000000000000001f40060c0081c00800010000100101001010010000100002007020060c005f00000000000000000",
      "0000000000000000000001f00060d0080300807010000000000000000000000101c02018020160c001f00000000000000000"
    ],
    "seq": [
      0,
      1,
      2,
      3,
      4,
      5,
      0,
      1,
      2,
      3,
      4,
      5
    ]
  },
  "Chip": {
    "fps": 12,
    "frames": [
      "000000000004920049200fff03801c0801009f9039f9c09f9009f9039f9c09f90080103801c0fff004920049200000000000",
      "000000000004920049200fff03801c0801009f9039f9c099900999039f9c09f90080103801c0fff004920049200000000000",
      "000000000004920049200fff03801c0801009f903909c09690096903909c09f90080103801c0fff004920049200000000000",
      "000000000004920049200fff03801c09f900a0503af5c0af500af503af5c0a05009f903801c0fff004920049200000000000",
      "000000000004920049200fff03bfdc0c0300dfb03dfbc0dfb00dfb03dfbc0dfb00c0303bfdc0fff004920049200000000000",
      "000000000004920049200fff03c03c0801009f9039f9c09f9009f9039f9c09f90080103c03c0fff004920049200000000000",
      "0000000000049200b6d01fff8280141801819f9829f9419f9819f9829f9419f9818018280141fff80b6d0049200000000000",
      "00000000000b6d0049202fff4180182801429f9419f9829f9429f9419f9829f9428014180182fff4049200b6d00000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      2,
      3,
      4,
      5,
      6,
      6,
      7,
      7,
      7,
      7,
      6,
      6,
      5,
      4,
      3,
      2,
      2,
      1,
      1
    ]
  },
  "Eye": {
    "fps": 12,
    "frames": [
      "000000000000000009000492003fc02402418f1811e88119882198411f8808f100402003fc00000000000000000000000000",
      "000000000000000000000000003fc0040200801010008100083492c1e9780fff00402003fc00000000000000000000000000",
      "000000000000000000000000003fc0049201a9583fffc18cd830cc410fc8087900402003fc00000000000000000000000000",
      "000000000000000000000090007fe007fe03c3fc187b81066820664107e8083d00402003fc00000000000000000000000000",
      "000000000000000009000492003fc024024183d8107a81066820664107e8083d00402003fc00000000000000000000000000",
      "000000000000000000000000003fc0049201a9583fffc1b3183330413f0809e100402003fc00000000000000000000000000",
      "000000000000000000000090007fe007fe03df1c1bd18133082330413f0809e100402003fc00000000000000000000000000",
      "000000000000000009000492003fc0240241bc1817a08166082660417e080bc100402003fc00000000000000000000000000",
      "000000000000000000000000003fc0049201a9583fffc199983198411f8808f100402003fc00000000000000000000000000",
      "000000000000000000000090007fe007fe03cf3c19e98119882198411f8808f100402003fc00000000000000000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      3,
      3,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      1,
      1,
      5,
      6,
      6,
      7,
      7,
      7,
      7,
      7,
      7,
      7,
      7,
      7,
      1,
      1,
      8,
      9,
      9
    ]
  },
  "Checklist": {
    "fps": 12,
    "frames": [
      "00000000001f20020c002080025bfc22800208001f00000000000001f000208002080020bfc20800208001f0000000000000",
      "00000000001f20020c002080025bfc22800208001f00000000000001f000208002080024bfc20800208001f0000000000000",
      "00000000001f20020c002080025bfc22800208001f00000000000001f000208002080024bfc22800208001f0000000000000",
      "00000000001f20020c002080025bfc22800208001f00000000000001f000208002080025bfc22800208001f0000000000000",
      "00000000001f20020c002080025bfc22800208001f00000000000001f20020c002080025bfc22800208001f0000000000000",
      "00000000001f4002080025bfc22800208001f00000000000001f20020c002080025bfc22800208001f000000000000000000",
      "00000000001f00025bfc22800208001f00000000000001f20020c002080025bfc22800208001f000000001f0000000000000",
      "00000000001f000208001f00000000000001f20020c002080025bfc22800208001f000000001f000208001f3fc0000000000",
      "00000000001f00000000000001f20020c002080025bfc22800208001f00000000000001f0002080020bfc1f0000000000000",
      "0000000000000001f20020c002080025bfc22800208001f00000000000001f000208002080020bfc208001f0000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      3,
      4,
      4,
      4,
      5,
      5,
      6,
      7,
      8,
      9,
      9
    ]
  },
  "Bug": {
    "fps": 12,
    "frames": [
      "0000000000060c00110000e000110021f081a0b00404007fc0044401c47024448044401a4b022e8801f00000000000000000",
      "00000060c00110000e002110019f00060b00404807fc01c45824460044403c440064e03ae9001f0800000000000000000000",
      "00000060c00110000e000110031f000a0b80404807fc0244401c47804440244581a4e002e8001f0000000000000000000000",
      "000000c1800220001c000220003e7074180080800ff8008880788c0088b0088801498065d6003e1000000000000000000000",
      "000000c1800220001c000223003e4004180780800ff90388e04888008880088801c97065d0003e0000000000000000000000",
      "0000000000060c00110000e002110019f00060b00404807fc01c45824460044403c440064e03ae9001f08000000000000000",
      "0000000000000000306000880007000088018f800505c0202403fe0122200e23c022201222c0d2700174000f800000000000",
      "0000000000000000306000880007000088000f9c1d0600202003fe0022201e2300222c02220052601975800f840000000000",
      "00000000000306000880007000088c00f90010601e02003fe40e2381222002220022200725c1974000f80000000000000000",
      "00000000000306000880007000088010f840d0580202003fe0022200e23812224022200d2581174400f80000000000000000",
      "00000030600088000700108800cf80030580202403fe00e22c12230022201e220032701d74800f8400000000000000000000",
      "000000306000880007000088018f800505c0202403fe0122200e23c022201222c0d2700174000f8000000000000000000000",
      "00000060c00110000e000110001f383a0c00404007fc0044403c46004458044400a4c032eb001f0800000000000000000000",
      "00000060c00110000e000111801f20020c03c04007fc81c4702444004440044400e4b832e8001f0000000000000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      2,
      3,
      3,
      4,
      4,
      0,
      0,
      5,
      5,
      6,
      6,
      7,
      7,
      8,
      8,
      9,
      9,
      10,
      10,
      11,
      11,
      12,
      12,
      13,
      13
    ]
  },
  "Checkmark": {
    "fps": 12,
    "frames": [
      "000000000000000000001ffc0380203002c30018300303186030cc0307a03032030020380201ffc000000000000000000000",
      "00000000000000000000000001ffc0380203002c30018300303186030cc0307a03032030020380201ffc0000000000000000",
      "000000000000000000001ffc0380203002c30018300303086030cc0307a03032030020380201ffc000000000000000000000",
      "000000000000000000001ffc0380203002c300183003030060304c0307a03032030020380201ffc000000000000000000000",
      "000000000000000000001ffc0380203002c300183003030060300c0303a03032030020380201ffc000000000000000000000",
      "000000000000000000001ffc0380203002c300183003030060300c0300a03002030020380201ffc000000000000000000000",
      "000000000000000000001ffc0380203002c30018300303002030000300203002030020380201ffc000000000000000000000",
      "000000000000000000001ffc0380203002c30020300203002030020300203002030020380201ffc000000000000000000000",
      "000000000000000000001ffc0380203002030020300203002030020300203002030020380201ffc000000000000000000000",
      "00000000000000000000000001ffc0380203002030020300203202030020300203002030020380201ffc0000000000000000",
      "0000000000000000000000000000001ffc0380203002030020300203302030020300203002030020380201ffc00000000000",
      "0000000000000000000000000000001ffc0380203002030020300203182030c20306203022030020380201ffc00000000000",
      "00000000000000000000000001ffc0380203002030020300203182030c20307a03032030020380201ffc0000000000000000",
      "000000000000000000001ffc0380203002030020300203186030ce0307a03032030020380201ffc000000000000000000000",
      "000000000000000000001ffc0380203002030018300303186030cc0307a03032030020380201ffc000000000000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      2,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      8,
      8,
      8,
      9,
      9,
      10,
      11,
      12,
      13,
      14
    ]
  },
  "Steps": {
    "fps": 12,
    "frames": [
      "0000000000000000000001c0000c3c0142402024041e4081040010400f04008040080407804040040400407ffc0000000000",
      "0000000000000000000001c0000c0c0147c0204404044083c4002040020401e040100401004070040400407ffc0000000000",
      "0000000000000000000001c0000c1c01414020f4040840808400784004040040403c0402004020040600407ffc0000000000"
    ],
    "seq": [
      0,
      1,
      1,
      1,
      1,
      2,
      2,
      2,
      2
    ]
  },
  "Beaker": {
    "fps": 12,
    "frames": [
      "00000000000000001f800204001980009000090000900009000108002040040200fff010008100080fff0000000000000000",
      "00000000000038001c4002180019000090000900009000088001060020100701804fe408004081f807e00000000000000000",
      "000000000000f00031000420007200011000090000880004600041800c0c013f2010020101c020e002700018000000000000",
      "00000000000038001c400218001900009000090000900008800106003c10043e80401c08004081f807e00000000000000000",
      "00000000000000001f800204001980009000090000900009000108003c40063200c0f010008100080fff0000000000000000",
      "000000000001c00023800184000980009000090000900011000608008f401f0a020060200101f810007e0000000000000000",
      "000000000000f00008c000420004e000880009000110006200182003810047f8040080380800704000e40001800000000000",
      "000000000001c000238001840009800090000900009000110006080081c01822027c20200101f810007e0000000000000000",
      "00000000000000001f8002040019800090000900009000090001080021c0042200a19011e08100080fff0000000000000000",
      "00000000000000001f8002040019800090000900009000090001080023c0044200c81013c08100080fff0000000000000000",
      "00000000000000001f80020400198000900009000090000900010800204005fa00e07013008100080fff0000000000000000",
      "00000000000000001f800204001980009000090000900009000108003040068200c8f010708100080fff0000000000000000",
      "00000000000000001f80020400198000900009000090000900010800204007c200c7d010838100080fff0000000000000000",
      "00000000000000001f80020400198000900009000090000900010800204007e200c110100f8100080fff0000000000000000",
      "00000000000000001f800204001980009000090000900009000108002040043a00fc5010078100080fff0000000000000000",
      "00000000000000001f800204001980009000090000900009000108002040040600ff9010008100080fff0000000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      2,
      3,
      4,
      5,
      6,
      6,
      7,
      7,
      8,
      8,
      9,
      9,
      10,
      10,
      11,
      11,
      12,
      12,
      13,
      13,
      14,
      14,
      15,
      15
    ]
  },
  "Glasses": {
    "fps": 12,
    "frames": [
      "00000000000000000000000000c0300a0501000810008270e4289143efdc0e9d0070e0000000000000000000000000000000",
      "00000000000000000000000000c0300a0501000810008270e4289143bf7c0b970070e0000000000000000000000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1
    ]
  },
  "Mailbox": {
    "fps": 12,
    "frames": [
      "000000000000000001c0001c00010007fc00892010510104101041017410104101fff001600016000160001e000000000000",
      "000000000000000001c0001c0001000ffc01892020d1020c1020c102f410104101fff001600016000160001e000000000000",
      "000000000000000001c0001c0001000ffc01f9207fd1043c1041c1040c103ec101fff001600016000160001e000000000000",
      "000000000000000001c0001c0001000ffc01f9203fd107c41083c10814107cc101fff001600016000160001e000000000000",
      "000000000000000001c0001c0001000ffc01f9203fd10244102dc1024410ffc10ffff001600016000160001e000000000000",
      "000000000000000001c0001c0001000ffc01f9207fd1043c1041c105cc1020c101fff001600016000160001e000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      2,
      3,
      3,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      3,
      3,
      5,
      5,
      1,
      1
    ]
  },
  "Network": {
    "fps": 12,
    "frames": [
      "000000000001f80076600d19014848148282841c284742879429e142e21438214141281a128098b0066e001f800000000000",
      "000000000001f80073600a8d014428144182421c2427c2478c25d0c2e10c3c09412098190a8088b0066e001f800000000000",
      "000000000001f8007de00943011218111183209c220fc2278c23c8c2e08c3904c11058188580c470076e001f800000000000",
      "000000000001f8007e600d33019198190883105c31074317a431c243e82438c2c184281c2580e25007be001f800000000000"
    ],
    "seq": [
      0,
      1,
      1,
      1,
      2,
      2,
      2,
      3,
      3,
      3,
      0,
      0,
      0,
      1,
      1,
      1,
      2,
      2,
      2,
      3,
      3,
      3
    ]
  },
  "Puzzle": {
    "fps": 12,
    "frames": [
      "00000000003fffc20204206042080420804206042026439e942979c2640420604201042010420604204043fffc0000000000",
      "000007fdfe4050240f02414024140240f024053273d4a121fe7f84852bce4ca0240f02402824028240f0240a027fbfe00000",
      "ff8ff808818198182201822018198180899e78a5240e71800000018e7024a51e7991018198180441804418198181101ff1ff"
    ],
    "seq": [
      0,
      1,
      1,
      1,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      1,
      1
    ]
  },
  "Gear": {
    "fps": 12,
    "frames": [
      "000000000000f000c930130c81000808f10090903204c22044220443204c0909008f1010008130c80c93000f000000000000",
      "0000000000007000e8b0130c8100080871819890220882204422044110440919818e1010008130c80d17000e000000000000",
      "0000000000071c009e40080600c01c18e042118421058320500a04c1a0842188420718380100c01004790038600000000000",
      "000000000000e000d270171c81001818f10090980a044320442204c220501909008f1818008130e80e93000f000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      1,
      2,
      2,
      2,
      3,
      3,
      3
    ]
  },
  "PiggyBank": {
    "fps": 12,
    "frames": [
      "000000000000e000110001100071c009f2010010100101004c300041000410018100100802006f4002940039c00000000000",
      "0000000000000000000001f00071c009f2010010100101004c300041000410018100100802006f4002940039c00000000000",
      "0000000000000000000001f00060c009f2010010100101004c300041000410018100100802006f4002940039c00000000000",
      "000000000000000000000000001f00060c009f2010010100101004c300041000410008100100862006960039c00000000000",
      "00000000000000001f00071c009f2008010100101004c10004300041001810020080200404002f4002940039c00000000000",
      "0000000e000110001100071c009f2010010100101004c300041000410018100100802006f400294002940039c00000000000",
      "00e0001300013000130006ec009f2010010100101004c300041000410018100100802006f400294002940039c00000000000",
      "00e0000e0000e0000e0001f00060c009f2010010100101004c300041000410018100100802006f4002940039c00000000000",
      "00c0001a0001a0001a0001f00060c009f2010010100101004c300041000410018100100802006f4002940039c00000000000",
      "00e0001900019000190000e0001f00060c009f2010010100101004c300041000410018100100802006f40039c00000000000",
      "0000000e0001100011000110001f00060c009f2010010100101004c300041000410018100100802006f40039c00000000000"
    ],
    "seq": [
      0,
      1,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      3,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10
    ]
  },
  "Hourglass": {
    "fps": 12,
    "frames": [
      "00000000000fff00801007fe002040020400204001f8000f0000f000168002240024400224007fe0080100fff00000000000",
      "00000000000fff00801007fe002040020400204001d8000f0000f0001280024400264002f4007fe0080100fff00000000000",
      "00000000000fff00801007fe00204002040020400108000f0000f0001480022400244003fc007fe0080100fff00000000000",
      "00000000000fff00801007fe00204002040020400108000b0000f00014800244002a4003fc007fe0080100fff00000000000",
      "00000000000fff00801007fe0020400204002040010800090000f00014800204002f4003fc007fe0080100fff00000000000",
      "00000000000fff00801007fe0020400204002040010800090000b00014800244003fc003fc007fe0080100fff00000000000",
      "00000000000fff00801007fe0020400204002040010800090000900012800244003fc003fc007fe0080100fff00000000000",
      "000000007001f900e07009fc00e0400204002080031800090000900010c002f4003fc003ff003c100e07009f800e00000000",
      "0070001900023000cf00331004418058080780800c18007df00041000c1e00ff200fe600f9800e20008c000b0000c0000000",
      "0000000000000003000c280142f074288942851428334281f4283f4285f4288b42f074280143000c00000000000000000000",
      "0000000c0000b40008a000618009e6008f200ffe007f007ff00c180780805808044180331000cf0002300019000070000000",
      "000000e00009f800e07003f90020f0027c003fc001f8000f00011000208002040020400e04009fc00e07001f900007000000",
      "00000000000fff00801007fe0020400204003fc001f8000f0000b000108002040020400204007fe0080100fff00000000000",
      "00000000000fff00801007fe0020400204003fc001f8000f0000f000148002040020400204007fe0080100fff00000000000",
      "00000000000fff00801007fe0020400204003dc001f8000f0000f000148002440024400204007fe0080100fff00000000000",
      "00000000000fff00801007fe0020400204003cc001f8000f0000f000148002440024400244007fe0080100fff00000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      2,
      3,
      3,
      4,
      4,
      5,
      5,
      6,
      6,
      6,
      7,
      7,
      8,
      9,
      10,
      11,
      11,
      12,
      12,
      13,
      13,
      14,
      14,
      15,
      15
    ]
  },
  "Meter": {
    "fps": 12,
    "frames": [
      "00000000000000000000000000000003fc00c9300a95018018140282000439c1c20e043fffc0000000000000000000000000",
      "00000000000000000000000000000003fc00c9300a95018018140282180438c1c206043fffc0000000000000000000000000",
      "00000000000000000000000000000003fc00c9300a950180181482820c043841c206043fffc0000000000000000000000000",
      "00000000000000000000000000000003fc00c9300a9501801814428204043861c206043fffc0000000000000000000000000",
      "00000000000000000000000000000003fc00c9300a9501801814228202043861c206043fffc0000000000000000000000000",
      "00000000000000000000000000000003fc00c9300a9501801814128203043821c206043fffc0000000000000000000000000",
      "00000000000000000000000000000003fc00c9300a9501801814028201843831c206043fffc0000000000000000000000000",
      "00000000000000000000000000000003fc00c9300a9501801814028200043839c207043fffc0000000000000000000000000"
    ],
    "seq": [
      0,
      1,
      2,
      3,
      4,
      5,
      5,
      6,
      6,
      6,
      6,
      7,
      7,
      7,
      7,
      7,
      7,
      7,
      6,
      6,
      6,
      6,
      6,
      6,
      6,
      5,
      5,
      5,
      5,
      5,
      5,
      5,
      5,
      5,
      6,
      6,
      6,
      6,
      6,
      6,
      6,
      6,
      7,
      7,
      7,
      7,
      7,
      7,
      7,
      7,
      7,
      6,
      6,
      6,
      6,
      6,
      6,
      6,
      6,
      6,
      6,
      5,
      5,
      4,
      3,
      2,
      2,
      1,
      1
    ]
  },
  "Compass": {
    "fps": 12,
    "frames": [
      "000000000000e0001f00064c008020104101249020e0820e0831f1820e0820e08124901041008020064c001f000000000000",
      "000000000000e0001f00064c008020110101289020c0820e0831f182060820608122901011008020064c001f000000000000",
      "000000000000e0001f00064c00802010010120902180821c0831f182070820308120901001008020064c001f000000000000",
      "000000000000e0001f00064c00802010010120902000827c0831f98207c820008120901001008020064c001f000000000000",
      "000000000000e0001f00064c00802010010120902000821f0837fd821f0820008120901001008020064c001f000000000000",
      "000000000000e0001f00064c0080201081012c9020c0820e0831f1820e0820608126901021008020064c001f000000000000",
      "000000000000e0001f00064c00802010210126902060820e0831f1820e0820c0812c901081008020064c001f000000000000",
      "000000000000e0001f00064c00802010110122902060820e0831f1820c0820c08128901101008020064c001f000000000000",
      "000000000000e0001f00064c008220106101269020e0820e0831f1820e0820c0812c901081008020064c001f000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      2,
      3,
      3,
      4,
      4,
      4,
      3,
      3,
      3,
      2,
      1,
      1,
      5,
      5,
      0,
      0,
      6,
      6,
      7,
      7,
      7,
      8,
      8
    ]
  },
  "Document": {
    "fps": 12,
    "frames": [
      "00000000000000007fc0080a008090080f00801008010084100841009f100841008410080100801007fe0000000000000000",
      "00000000000000003fe00401004018040180401804018042180421804f980421804218040180401803ff0000000000000000",
      "00000000000003000fe80102801028010280102801028010a8010a8013e8010a8010a8010280103800ff8000000000000000",
      "000000000000070007c800848008480084800848008480084800848009c800848008480084800878007f8000000000000000",
      "0000000000001f0003080050800508005080050800508005080053800508005080050800508005f8003f8000000000000000",
      "0000000000003f0002080020800208002080020800218002180027800218002180020800208003f8000f8000000000000000",
      "0000000000001f00070800408004080040800408004280042800478004a8004280040800408004f800378000000000000000",
      "0000000000001f001e08020080200802008020080210802108021c802708021080200802008021f801e18000000000000000",
      "00000000000000007ff00801008010080100801008010084100841009f100841008410080100801007fe0000000000000000",
      "00000000000000007fe00803008010080100801008010084100841009f100841008410080100801007fe0000000000000000",
      "00000000000000007fe00805008070080100801008010084100841009f100841008410080100801007fe0000000000000000"
    ],
    "seq": [
      0,
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      8,
      8,
      8,
      8,
      8,
      9,
      10,
      10
    ]
  },
  "Toolbox": {
    "fps": 12,
    "frames": [
      "000000000000f0001080026400294007fe00801010008160681fff8160681000810008100081fff800000000000000000000",
      "00000000000000001f8002f4007fe00801010008160681fff81fff8160681000810008100081fff800000000000000000000",
      "00000000000000000f000fff010008160681fff810e180c5501fff8160681000810008100081fff800000000000000000000",
      "0000000000000000fff0160681fff819fd815e1810d580c7701fff8160681000810008100081fff800000000000000000000",
      "0000000000000000fff01fff819fd815e1810d581c7780e3701fff8160681000810008100081fff800000000000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      2,
      3,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      4,
      3,
      2,
      1,
      1
    ]
  },
  "Terminal": {
    "fps": 12,
    "frames": [
      "000000000000000000003fffc31004310043fffc300043000431144322243144430004300043fffc00000000000000000000",
      "000000000000000000003fffc31004310043fffc300043000431044320243104430004300043fffc00000000000000000000"
    ],
    "seq": [
      0,
      1,
      1,
      1,
      0,
      0,
      0,
      0,
      1,
      1,
      1,
      0,
      0,
      0,
      0,
      1,
      1,
      1
    ]
  },
  "Stopwatch": {
    "fps": 12,
    "frames": [
      "00000000000000001f800108000f000060001f8002040044200841008410084100821008110040200204001f800000000000",
      "0000000000000000000001f800108000f0001f8002040044200841008410084100821008110040200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200841008410084100841008210042200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200841008410084100841008410044200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200841008410084100841008810048200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200841008410084100881009010040200204001f800000000000",
      "00000000000000001f800108000f000060001f800204004420084100841008c100b01008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f80020400442008410084100bc100801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f800204004420084100b41008c100801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200941008c10084100801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f800204004c2008c1008410084100801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200841008410084100801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040046200861008410084100801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200851008610084100801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200841008590086100801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200841008410087900801008010040200204001f800000000000",
      "00000000000000001f800108000f000060001f8002040044200841008410086100819008010040200204001f800000000000"
    ],
    "seq": [
      0,
      1,
      1,
      1,
      2,
      2,
      2,
      3,
      3,
      3,
      4,
      4,
      4,
      5,
      5,
      5,
      6,
      6,
      6,
      7,
      7,
      7,
      8,
      8,
      8,
      9,
      9,
      9,
      10,
      10,
      10,
      11,
      11,
      11,
      12,
      12,
      12,
      13,
      13,
      13,
      14,
      14,
      14,
      15,
      15,
      15,
      16,
      16,
      16,
      1,
      1,
      1
    ]
  }
};

/**
 * claude-dev-design — Authentic Clawd Lottie Mascot, Dot-Matrix Space Sky & UX Engine
 *
 * Supports BOTH:
 *  1) Authentic claude.dev Clawd Lottie animations (via local lottie_canvas.min.js +
 *     clawd-data.js or HTTP paths) — works offline AND under file://!
 *  2) Zero-dependency 12x9 pure-Canvas Clawd pixel sprite fallback (exact clawd-mark.png
 *     silhouette proportions + astronaut space helmet mode).
 */

const REDUCED_MQ = () => matchMedia("(prefers-reduced-motion: reduce)");
const LOTTIE_RATIO = 1850 / 2750;
const cloneAnim = (obj) => (typeof structuredClone === "function" ? structuredClone(obj) : JSON.parse(JSON.stringify(obj)));

function getLottieData(key) {
  const store = typeof window !== "undefined" ? window.CLAWD_ANIM_DATA : null;
  return store && store[key] ? cloneAnim(store[key]) : null;
}

function loadLottieClip(lottie, container, key, { loop = false, autoplay = false, basePath = "" } = {}) {
  const data = getLottieData(key);
  if (data) {
    return lottie.loadAnimation({ container, renderer: "canvas", loop, autoplay, animationData: data });
  }
  const fileMap = {
    looking: "clawd-looking.json",
    waving: "clawd-waving.json",
    walking: "clawd-walking.json",
    turning: "Clawd-Turning.json",
    jumping: "Clawd-Jumping.json",
    coffee: "Clawd-Coffee.json",
    thinking: "Clawd-Thinking.json",
    laptop: "Clawd-Laptop.json",
    spark: "Clawd-Spark.json",
  };
  return lottie.loadAnimation({
    container,
    renderer: "canvas",
    loop,
    autoplay,
    path: `${basePath}${fileMap[key] || key}`,
  });
}

/* ==========================================================================
   1. Directional 4x3 Gaze Sector Math + Lottie Gaze-Map Extractor
   ========================================================================== */

function pickGazeSector(dx, dy) {
  const dist = Math.hypot(dx, dy) || 1;
  const col = dx < -0.28 * dist ? 0 : dx > 0.28 * dist ? 2 : 1;
  const row = Math.min(3, Math.max(0, Math.floor(((dy / dist) + 1) / 2 * 4)));
  return { col, row };
}

/**
 * Exact claude.dev Lottie-Canvas gaze-map builder: scans every frame of
 * clawd-looking.json via getImageData(), finds dark eye pixels in the upper 60%
 * of the body bbox, and maps them to a 4x3 directional frame lookup table.
 */
function buildGazeMap(container, lottieAnim) {
  const canvas = container.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const total = Math.floor(lottieAnim.totalFrames);

  const measure = () => {
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    let x0 = canvas.width, x1 = 0, y0 = canvas.height, y1 = 0;
    for (let y = 0; y < canvas.height; y += 2) {
      for (let x = 0; x < canvas.width; x += 2) {
        if (data[(y * canvas.width + x) * 4 + 3] > 10) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
    }
    const eyeCutY = y0 + (y1 - y0) * 0.6;
    let ex = 0, ey = 0, n = 0;
    for (let y = y0; y < eyeCutY; y++) {
      for (let x = x0; x <= x1; x++) {
        const idx = (y * canvas.width + x) * 4;
        if (data[idx + 3] > 10 && data[idx] < 70 && data[idx + 1] < 70 && data[idx + 2] < 70) {
          ex += x; ey += y; n++;
        }
      }
    }
    return { eye: n ? [ex / n, ey / n] : null, box: [x0, x1, y0, y1] };
  };

  lottieAnim.goToAndStop(0, true);
  const base = measure();
  const offsets = [];
  for (let f = 0; f < total; f++) {
    lottieAnim.goToAndStop(f, true);
    const m = measure();
    offsets.push(m.eye && base.eye ? [m.eye[0] - base.eye[0], m.eye[1] - base.eye[1]] : null);
  }
  lottieAnim.goToAndStop(0, true);

  const valid = offsets.map((o, f) => (o ? { f, dx: o[0], dy: o[1] } : null)).filter(Boolean);
  const grid = Array.from({ length: 4 }, () => [null, null, null]);
  if (valid.length) {
    const maxDx = Math.max(...valid.map((v) => Math.abs(v.dx))) || 1;
    const minDy = Math.min(...valid.map((v) => v.dy));
    const maxDy = Math.max(...valid.map((v) => v.dy));
    for (const v of valid) {
      const c = v.dx < -0.33 * maxDx ? 0 : v.dx > 0.33 * maxDx ? 2 : 1;
      const r = Math.min(3, Math.floor(((v.dy - minDy) / Math.max(1e-6, maxDy - minDy)) * 4));
      const cur = grid[r][c];
      if (cur === null || Math.hypot(v.dx, v.dy) > Math.hypot(offsets[cur][0], offsets[cur][1])) {
        grid[r][c] = v.f;
      }
    }
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 3; c++) {
        if (grid[r][c] === null) grid[r][c] = grid[r][1] ?? grid[r][0] ?? grid[r][2];
      }
    }
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 3; c++) {
        if (grid[r][c] === null) {
          for (let r2 = 0; r2 < 4; r2++) {
            if (grid[r2][c] !== null) { grid[r][c] = grid[r2][c]; break; }
          }
        }
      }
    }
  }
  const [x0, x1, , y1] = base.box;
  return { frames: offsets, grid, cx: (x0 + x1) / 2 / canvas.width, feet: y1 / canvas.height, fracW: (x1 - x0) / canvas.width };
}

function pickGazeFrame(gazeMap, dx, dy) {
  if (!gazeMap?.grid) return 0;
  const { col, row } = pickGazeSector(dx, dy);
  return gazeMap.grid[row][col] ?? 0;
}

/* ==========================================================================
   2. Pure-Canvas Exact 12x9 Clawd Sprite (Astronaut + Zero-Dep Fallback)
   ========================================================================== */

const DEFAULT_PALETTE = {
  body: "#d97757",
  shade: "#b55a3c",
  eye: "#141413",
  helmet: "#cfcabf",
  visor: "rgba(250, 249, 245, 0.34)",
  accent: "#faf9f5",
};

function drawMascotFrame(ctx, px, state, palette = DEFAULT_PALETTE) {
  const W = 18, H = 16;
  ctx.clearRect(0, 0, W * px, H * px);
  const put = (x, y, w, h, color) => {
    ctx.fillStyle = color;
    ctx.fillRect(x * px, y * px, w * px, h * px);
  };

  const flip = state.facing < 0;
  ctx.save();
  if (flip) {
    ctx.translate(W * px, 0);
    ctx.scale(-1, 1);
  }

  const bobY = state.walkStep === 1 || state.walkStep === 3 ? -1 : 0;
  const ox = 3; // centers 12-wide Clawd inside 18-wide stage
  const by = 5 + bobY;

  if (state.astronaut) {
    put(ox + 1, by - 3, 10, 1, palette.helmet);
    put(ox, by - 2, 1, 8, palette.helmet);
    put(ox + 11, by - 2, 1, 8, palette.helmet);
    put(ox + 1, by + 6, 10, 1, palette.helmet);
    put(ox + 1, by - 2, 10, 8, palette.visor);
  }

  // Exact clawd-mark.png proportions: 8x6 torso + 2x2 side arms + 4 legs (1x2)
  put(ox + 2, by, 8, 6, palette.body);
  put(ox + 2, by + 5, 8, 1, palette.shade);

  const wave = state.wavePhase || 0;
  if (wave > 0) {
    put(ox, by + 2, 2, 2, palette.body);
    const armY = wave === 1 ? by + 1 : wave === 2 ? by - 1 : by - 2;
    put(ox + 10, armY, 2, 2, palette.body);
  } else {
    put(ox, by + (state.walkStep === 1 ? 1 : 2), 2, 2, palette.body);
    put(ox + 10, by + (state.walkStep === 3 ? 1 : 2), 2, 2, palette.body);
  }

  // Four Clawd legs at exact mark offsets (+2, +4, +7, +9)
  const l1 = state.walkStep === 1 ? 1 : 2;
  const l2 = state.walkStep === 3 ? 1 : 2;
  put(ox + 2, by + 6, 1, l1, palette.body);
  put(ox + 4, by + 6, 1, l2, palette.body);
  put(ox + 7, by + 6, 1, l1, palette.body);
  put(ox + 9, by + 6, 1, l2, palette.body);

  // Expressive square black eyes (+3 and +8, shifting +/-1 with gaze)
  const gx = Math.max(-1, Math.min(1, flip ? -(state.gazeX || 0) : (state.gazeX || 0)));
  const gy = Math.max(0, Math.min(1, state.gazeY || 0));
  const ex1 = ox + 3 + gx;
  const ex2 = ox + 8 + gx;
  const ey = by + 1 + gy;
  if (!state.blink) {
    put(ex1, ey, 1, 1, palette.eye);
    put(ex2, ey, 1, 1, palette.eye);
  }

  if (state.astronaut) {
    put(ox + 2, by - 1, 2, 1, palette.accent);
    put(ox + 2, by, 1, 1, palette.accent);
  }

  ctx.restore();
}

/* ==========================================================================
   3. Navbar Clawd Mascot (Authentic Lottie Gaze+Wave w/ Canvas Fallback)
   ========================================================================== */

function mountNavMascot(container, { px = 3, basePath = "../resources/clawd/", palette = DEFAULT_PALETTE, signal } = {}) {
  const hasLottie = typeof window !== "undefined" && window.lottie && (getLottieData("looking") || location.protocol !== "file:");
  if (hasLottie) {
    return mountClawdNavLottie(container, { px, basePath, signal });
  }
  return mountNavMascotCanvas(container, { px, palette, signal });
}

function mountClawdNavLottie(container, { px = 3, basePath = "../resources/clawd/", signal } = {}) {
  const lottie = window.lottie;
  const clipW = Math.round(14.4 * px);
  const fullW = Math.round(clipW / 0.433);
  const fullH = Math.round(fullW * LOTTIE_RATIO);
  const clipH = Math.round(0.49 * fullH);
  const offLeft = -Math.round(0.269 * fullW);
  const offTop = -Math.round(0.505 * fullH);

  const clip = document.createElement("span");
  clip.className = "clawd clawd-clip";
  clip.style.cssText = `display:inline-block;position:relative;width:${clipW}px;height:${clipH}px;overflow:visible;vertical-align:middle;cursor:pointer;`;

  const lookBox = document.createElement("span");
  lookBox.style.cssText = `display:block;position:absolute;width:${fullW}px;height:${fullH}px;left:${offLeft}px;top:${offTop}px;`;
  const waveBox = document.createElement("span");
  waveBox.style.cssText = `display:block;position:absolute;width:${fullW}px;height:${fullH}px;left:${offLeft}px;top:${offTop}px;visibility:hidden;`;

  clip.append(lookBox, waveBox);
  container.replaceChildren(clip);

  let gazeMap = null;
  let waving = false;
  let waveReady = false;
  let waveTimer = 0;
  let lastPointer = 0;

  const lookAnim = loadLottieClip(lottie, lookBox, "looking", { loop: false, autoplay: false, basePath });
  const waveAnim = loadLottieClip(lottie, waveBox, "waving", { loop: false, autoplay: false, basePath });

  lookAnim.addEventListener("DOMLoaded", () => {
    try { gazeMap = buildGazeMap(lookBox, lookAnim); } catch {}
    lookAnim.goToAndStop(0, true);
  });
  waveAnim.addEventListener("DOMLoaded", () => {
    waveAnim.goToAndStop(0, true);
    waveReady = true;
  });

  const endWave = () => {
    waving = false;
    clearTimeout(waveTimer);
    waveAnim.goToAndStop(0, true);
    waveBox.style.visibility = "hidden";
    lookBox.style.visibility = "";
  };
  waveAnim.addEventListener("complete", endWave);

  const triggerWave = () => {
    if (REDUCED_MQ().matches || waving || !waveReady) return;
    waving = true;
    lookBox.style.visibility = "hidden";
    waveBox.style.visibility = "";
    const maxF = Math.max(1, Math.floor(waveAnim.totalFrames) - 1);
    waveAnim.playSegments([[0, maxF], [maxF, 0]], true);
    clearTimeout(waveTimer);
    waveTimer = setTimeout(endWave, 3400);
  };

  addEventListener("pointermove", (e) => {
    lastPointer = performance.now();
    if (!gazeMap || waving || REDUCED_MQ().matches) return;
    const r = lookBox.getBoundingClientRect();
    const frame = pickGazeFrame(gazeMap, e.clientX - (r.left + r.width / 2), e.clientY - (r.top + r.height * 0.5));
    lookAnim.goToAndStop(frame, true);
  }, { passive: true, signal });

  clip.addEventListener("mouseenter", () => {
    if (performance.now() - lastPointer <= 400) triggerWave();
  }, { signal });
  clip.addEventListener("click", triggerWave, { signal });

  const stop = () => {
    clearTimeout(waveTimer);
    lookAnim.destroy();
    waveAnim.destroy();
  };
  signal?.addEventListener("abort", stop);
  return { el: clip, wave: triggerWave, stop };
}

function mountNavMascotCanvas(container, { px = 3, palette = DEFAULT_PALETTE, signal } = {}) {
  const wrap = document.createElement("span");
  wrap.className = "clawd";
  wrap.style.cssText = `display:inline-block;position:relative;width:${18 * px}px;height:${16 * px}px;cursor:pointer;`;
  const canvas = document.createElement("canvas");
  canvas.width = 18 * px;
  canvas.height = 16 * px;
  canvas.setAttribute("aria-hidden", "true");
  wrap.appendChild(canvas);
  container.replaceChildren(wrap);

  const ctx = canvas.getContext("2d");
  const state = { facing: 1, gazeX: 0, gazeY: 0, blink: false, wavePhase: 0, walkStep: 0 };
  const paint = () => drawMascotFrame(ctx, px, state, palette);
  paint();
  if (REDUCED_MQ().matches) return { el: wrap, stop() {} };

  let lastMove = 0, waving = false, waveTimer = 0;
  addEventListener("pointermove", (e) => {
    lastMove = performance.now();
    if (waving) return;
    const r = canvas.getBoundingClientRect();
    const { col, row } = pickGazeSector(e.clientX - (r.left + r.width / 2), e.clientY - (r.top + r.height * 0.5));
    state.gazeX = col - 1;
    state.gazeY = row >= 2 ? 1 : 0;
    paint();
  }, { passive: true, signal });

  const triggerWave = () => {
    if (waving) return;
    waving = true;
    const seq = [1, 2, 3, 2, 3, 2, 1, 0];
    let i = 0;
    const step = () => {
      state.wavePhase = seq[i++];
      paint();
      if (i < seq.length) waveTimer = setTimeout(step, 85);
      else waving = false;
    };
    step();
  };

  wrap.addEventListener("mouseenter", () => { if (performance.now() - lastMove <= 400) triggerWave(); }, { signal });
  wrap.addEventListener("click", triggerWave, { signal });
  const blinkIv = setInterval(() => {
    if (document.hidden || waving) return;
    state.blink = true; paint();
    setTimeout(() => { state.blink = false; paint(); }, 130);
  }, 4200);

  const stop = () => { clearInterval(blinkIv); clearTimeout(waveTimer); };
  signal?.addEventListener("abort", stop);
  return { el: wrap, wave: triggerWave, stop };
}

/* ==========================================================================
   4. Edge-Patrolling Clawd (Authentic Lottie Walking + Acts w/ Canvas Fallback)
   ========================================================================== */

function mountEdgePatrol(hostEl, { px = 2.7, speed = 26, basePath = "../resources/clawd/", palette = DEFAULT_PALETTE, signal } = {}) {
  const hasLottie = typeof window !== "undefined" && window.lottie && (getLottieData("walking") || location.protocol !== "file:");
  if (hasLottie) {
    return mountEdgePatrolLottie(hostEl, { px, speed, basePath, signal });
  }
  return mountEdgePatrolCanvas(hostEl, { px: Math.round(px), speed, palette, signal });
}

function mountEdgePatrolLottie(hostEl, { px = 2.7, speed = 26, basePath = "../resources/clawd/", signal } = {}) {
  if (getComputedStyle(hostEl).position === "static") hostEl.style.position = "relative";
  const lottie = window.lottie;
  const bodyW = 22 * px;
  const stageW = Math.round(bodyW / 0.433);
  const stageH = Math.round(stageW * LOTTIE_RATIO);

  const rail = document.createElement("div");
  rail.className = "clawd-perch";
  rail.style.cssText = `position:absolute;top:${-stageH + 2}px;left:0;right:0;height:${stageH}px;pointer-events:none;overflow:visible;z-index:4;`;

  const makeBox = (hidden = false) => {
    const d = document.createElement("div");
    d.className = "clawd";
    d.style.cssText = `position:absolute;bottom:0;width:${stageW}px;height:${stageH}px;pointer-events:auto;cursor:pointer;${hidden ? "visibility:hidden;" : ""}`;
    rail.appendChild(d);
    return d;
  };

  const walkBox = makeBox(false);
  const lookBox = makeBox(true);
  const actBox = makeBox(true);
  hostEl.appendChild(rail);

  let x = Math.max(0, hostEl.clientWidth - stageW - 12);
  let dir = -1;
  let walking = true;
  let walkLooping = false;
  let acting = false;
  let stopped = false;
  let gazeMap = null;
  let activeActAnim = null;

  const syncPos = () => {
    const tf = dir < 0 ? "scaleX(-1)" : "none";
    walkBox.style.left = `${Math.round(x)}px`;
    walkBox.style.transform = tf;
    lookBox.style.left = `${Math.round(x)}px`;
    actBox.style.left = `${Math.round(x)}px`;
    actBox.style.transform = tf;
  };
  syncPos();

  const walkAnim = loadLottieClip(lottie, walkBox, "walking", { loop: true, autoplay: false, basePath });
  const lookAnim = loadLottieClip(lottie, lookBox, "looking", { loop: false, autoplay: false, basePath });

  const startWalk = () => {
    if (stopped || acting || REDUCED_MQ().matches) return;
    walking = true;
    walkLooping = false;
    lookBox.style.visibility = "hidden";
    walkBox.style.visibility = "";
    syncPos();
    walkAnim.loop = false;
    walkAnim.playSegments([0, 4], true);
  };

  const pauseLook = () => {
    if (stopped || acting) return;
    walking = false;
    walkLooping = false;
    walkAnim.stop();
    walkAnim.goToAndStop(0, true);
    walkBox.style.visibility = "hidden";
    lookBox.style.visibility = "";
    lookAnim.goToAndStop(0, true);
  };

  lookAnim.addEventListener("DOMLoaded", () => {
    try { gazeMap = buildGazeMap(lookBox, lookAnim); } catch {}
    lookAnim.goToAndStop(0, true);
  });

  walkAnim.addEventListener("DOMLoaded", () => {
    if (REDUCED_MQ().matches) pauseLook();
    else startWalk();
  });

  walkAnim.addEventListener("complete", () => {
    if (walking && !acting && !stopped) {
      walkLooping = true;
      walkAnim.loop = true;
      walkAnim.playSegments([8, 24], true);
    }
  });

  let lastFrame = -1;
  walkAnim.addEventListener("enterFrame", () => {
    if (!walking || !walkLooping || acting || stopped) return;
    const f = Math.floor(walkAnim.currentFrame);
    if (f === lastFrame) return;
    lastFrame = f;
    const maxX = Math.max(0, hostEl.clientWidth - stageW);
    x += (speed / 12) * dir;
    if (x <= 0) { x = 0; dir = 1; }
    else if (x >= maxX) { x = maxX; dir = -1; }
    syncPos();
  });

  addEventListener("mousemove", (e) => {
    if (stopped || walking || acting || !gazeMap || lookBox.style.visibility === "hidden") return;
    const r = lookBox.getBoundingClientRect();
    lookAnim.goToAndStop(pickGazeFrame(gazeMap, e.clientX - (r.left + r.width / 2), e.clientY - (r.top + r.height * 0.45)), true);
  }, { passive: true, signal });

  // Play an authentic Clawd idle act (coffee, thinking, laptop, spark, waving)
  const playAct = (key) => {
    if (stopped || acting || REDUCED_MQ().matches) return;
    acting = true;
    walking = false;
    walkAnim.stop();
    walkBox.style.visibility = "hidden";
    lookBox.style.visibility = "hidden";
    actBox.replaceChildren();
    actBox.style.visibility = "";
    syncPos();
    activeActAnim = loadLottieClip(lottie, actBox, key, { loop: false, autoplay: false, basePath });
    const finish = () => {
      if (activeActAnim) { activeActAnim.destroy(); activeActAnim = null; }
      actBox.style.visibility = "hidden";
      acting = false;
      startWalk();
    };
    activeActAnim.addEventListener("DOMLoaded", () => {
      const total = Math.max(1, Math.floor(activeActAnim.totalFrames));
      if (key === "coffee") {
        const holdF = Math.round(total * 0.55);
        const onMid = () => {
          activeActAnim.removeEventListener("complete", onMid);
          setTimeout(() => {
            if (!stopped && activeActAnim) {
              activeActAnim.addEventListener("complete", finish);
              activeActAnim.playSegments([holdF, total], true);
            }
          }, 3200);
        };
        activeActAnim.addEventListener("complete", onMid);
        activeActAnim.playSegments([0, holdF], true);
      } else {
        activeActAnim.addEventListener("complete", finish);
        activeActAnim.playSegments([0, total], true);
      }
    });
  };

  // Click to jump!
  const onClick = () => playAct("jumping");
  walkBox.addEventListener("click", onClick, { signal });
  lookBox.addEventListener("click", () => playAct("waving"), { signal });

  // Walk / look-pause rhythm
  let nextToggle = performance.now() + 2600 + Math.random() * 2200;
  let rafId = 0;
  const tick = (now) => {
    if (stopped) return;
    if (!acting && !REDUCED_MQ().matches && now >= nextToggle) {
      if (walking) { pauseLook(); nextToggle = now + 1500 + Math.random() * 2000; }
      else { startWalk(); nextToggle = now + 2400 + Math.random() * 2400; }
    }
    rafId = requestAnimationFrame(tick);
  };
  rafId = requestAnimationFrame(tick);

  // Weighted idle act scheduler (every 10s, 55% chance)
  const actPool = [["coffee", 10], ["thinking", 10], ["laptop", 9], ["spark", 6], ["waving", 5]];
  const recent = [];
  const actIv = setInterval(() => {
    if (stopped || document.hidden || acting || REDUCED_MQ().matches || Math.random() > 0.55) return;
    const avail = actPool.filter(([k]) => !recent.includes(k));
    const sum = avail.reduce((s, [, w]) => s + w, 0);
    let r = Math.random() * sum;
    let pick = avail[0][0];
    for (const [k, w] of avail) { if ((r -= w) <= 0) { pick = k; break; } }
    recent.push(pick);
    if (recent.length > 2) recent.shift();
    playAct(pick);
  }, 10000);

  const stop = () => {
    stopped = true;
    cancelAnimationFrame(rafId);
    clearInterval(actIv);
    walkAnim.destroy();
    lookAnim.destroy();
    if (activeActAnim) activeActAnim.destroy();
    rail.remove();
  };
  signal?.addEventListener("abort", stop);
  return { el: rail, playAct, stop };
}

function mountEdgePatrolCanvas(hostEl, { px = 3, speed = 26, palette = DEFAULT_PALETTE, signal } = {}) {
  if (getComputedStyle(hostEl).position === "static") hostEl.style.position = "relative";
  const w = 18 * px, h = 16 * px;
  const stage = document.createElement("div");
  stage.style.cssText = `position:absolute;top:${-h + 2 * px}px;left:0;right:0;height:${h}px;pointer-events:none;overflow:visible;z-index:4;`;
  const actor = document.createElement("div");
  actor.style.cssText = `position:absolute;bottom:0;left:0;width:${w}px;height:${h}px;pointer-events:auto;cursor:pointer;`;
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h; canvas.style.imageRendering = "pixelated";
  actor.appendChild(canvas); stage.appendChild(actor); hostEl.appendChild(stage);

  const ctx = canvas.getContext("2d");
  let x = Math.max(0, hostEl.clientWidth - w - 24);
  let walking = true, stopped = false, lastStep = performance.now(), rafId = 0;
  const state = { facing: -1, gazeX: 0, gazeY: 0, walkStep: 0 };
  const paint = () => { actor.style.transform = `translateX(${Math.round(x)}px)`; drawMascotFrame(ctx, px, state, palette); };
  paint();
  if (REDUCED_MQ().matches) return { el: stage, stop: () => stage.remove() };

  const loop = (now) => {
    if (stopped) return;
    if (walking && now - lastStep >= 1000 / 12) {
      lastStep = now;
      state.walkStep = (state.walkStep + 1) % 4;
      const maxX = Math.max(0, hostEl.clientWidth - w);
      x += (speed / 12) * state.facing;
      if (x <= 0) { x = 0; state.facing = 1; } else if (x >= maxX) { x = maxX; state.facing = -1; }
      paint();
    }
    rafId = requestAnimationFrame(loop);
  };
  rafId = requestAnimationFrame(loop);
  const stop = () => { stopped = true; cancelAnimationFrame(rafId); stage.remove(); };
  signal?.addEventListener("abort", stop);
  return { el: stage, stop };
}

/* ==========================================================================
   5. Easter Egg Page Walker ("clawd") + Floating Space-Helmet Astronaut
   ========================================================================== */

function spawnPageWalker({ bottom = 0, px = 3, speed = 64, basePath = "../resources/clawd/", palette = DEFAULT_PALETTE } = {}) {
  if (REDUCED_MQ().matches) return null;
  const hasLottie = typeof window !== "undefined" && window.lottie && (getLottieData("walking") || location.protocol !== "file:");
  if (hasLottie) {
    const lottie = window.lottie;
    const stageW = Math.round(Math.max(44, 22 * px) / 0.433);
    const stageH = Math.round(stageW * LOTTIE_RATIO);
    const wrap = document.createElement("div");
    wrap.style.cssText = `position:fixed;left:0;bottom:${bottom}px;z-index:1200;cursor:pointer;transform:translateX(${-stageW}px);will-change:transform;`;
    const box = document.createElement("div");
    box.className = "clawd";
    box.style.cssText = `width:${stageW}px;height:${stageH}px;pointer-events:none;`;
    wrap.appendChild(box);
    document.body.appendChild(wrap);

    let x = -stageW, walking = true, looping = false, stopped = false, lastF = -1;
    const anim = loadLottieClip(lottie, box, "walking", { loop: true, autoplay: false, basePath });
    const startWalk = () => {
      walking = true; looping = false; box.style.transform = "none";
      anim.loop = false; anim.playSegments([0, 4], true);
    };
    anim.addEventListener("DOMLoaded", startWalk);
    anim.addEventListener("complete", () => { if (walking && !stopped) { looping = true; anim.loop = true; anim.playSegments([8, 24], true); } });
    anim.addEventListener("enterFrame", () => {
      if (!walking || !looping || stopped) return;
      const f = Math.floor(anim.currentFrame);
      if (f === lastF) return;
      lastF = f;
      x += speed / 12;
      wrap.style.transform = `translateX(${Math.round(x)}px)`;
      if (x > innerWidth + 24) stop();
    });

    wrap.addEventListener("click", () => {
      wrap.animate(
        [
          { transform: `translateX(${Math.round(x)}px) translateY(0)` },
          { transform: `translateX(${Math.round(x + 10)}px) translateY(-26px)`, offset: 0.45 },
          { transform: `translateX(${Math.round(x + 20)}px) translateY(0)` },
        ],
        { duration: 520, easing: "cubic-bezier(0.22, 1, 0.36, 1)" }
      );
    });

    let nextToggle = performance.now() + 2600 + Math.random() * 2400;
    let rafId = 0;
    const loop = (now) => {
      if (stopped) return;
      if (now >= nextToggle) {
        if (walking) { walking = false; looping = false; anim.stop(); anim.goToAndStop(0, true); box.style.transform = Math.random() < 0.5 ? "scaleX(-1)" : "none"; nextToggle = now + 900 + Math.random() * 1400; }
        else { startWalk(); nextToggle = now + 2600 + Math.random() * 2400; }
      }
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);

    function stop() { stopped = true; cancelAnimationFrame(rafId); anim.destroy(); wrap.remove(); }
    return { stop };
  }

  // Canvas fallback
  const w = 18 * px, h = 16 * px;
  const wrap = document.createElement("div");
  wrap.style.cssText = `position:fixed;left:0;bottom:${bottom}px;z-index:1200;cursor:pointer;`;
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h; canvas.style.imageRendering = "pixelated";
  wrap.appendChild(canvas); document.body.appendChild(wrap);
  const ctx = canvas.getContext("2d");
  let x = -w, stopped = false, lastStep = performance.now(), rafId = 0;
  const state = { facing: 1, gazeX: 1, gazeY: 0, walkStep: 0 };
  const stop = () => { stopped = true; cancelAnimationFrame(rafId); wrap.remove(); };
  const loop = (now) => {
    if (stopped) return;
    if (now - lastStep >= 1000 / 12) {
      lastStep = now; state.walkStep = (state.walkStep + 1) % 4; x += speed / 12;
      wrap.style.transform = `translateX(${Math.round(x)}px)`;
      drawMascotFrame(ctx, px, state, palette);
      if (x > innerWidth + 24) return stop();
    }
    rafId = requestAnimationFrame(loop);
  };
  rafId = requestAnimationFrame(loop);
  return { stop };
}

function mountFloatingAstro(stageEl, { px = 5, home = { x: 0.5, y: 0.54 }, palette = DEFAULT_PALETTE } = {}) {
  const w = 18 * px, h = 16 * px;
  const wrap = document.createElement("div");
  wrap.className = "astro-float";
  wrap.style.cssText = `position:absolute;left:${home.x * 100}%;top:${home.y * 100}%;margin-left:${-w / 2}px;margin-top:${-h / 2}px;width:${w}px;height:${h}px;pointer-events:none;`;
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h; canvas.style.imageRendering = "pixelated";
  canvas.setAttribute("aria-hidden", "true");
  wrap.appendChild(canvas);
  stageEl.replaceChildren(wrap);
  drawMascotFrame(canvas.getContext("2d"), px, { facing: 1, gazeX: 0, gazeY: 0, astronaut: true }, palette);

  return {
    el: wrap,
    getRect() {
      const sr = stageEl.getBoundingClientRect();
      const ar = wrap.getBoundingClientRect();
      return { left: ar.left - sr.left, top: ar.top - sr.top, w: ar.width, h: ar.height };
    },
    stop() { wrap.remove(); },
  };
}

/* ==========================================================================
   6. Procedural 9px Dot-Matrix Space Sky Canvas (Moon + Saturn + Meteors)
   ========================================================================== */

function hash2(x, y, seed) {
  let h = Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(seed | 0, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
function smoothstep(t) {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}
function vnoise2(x, y, seed, scale = 1, t = 0) {
  const sx = x / scale, sy = y / scale + t;
  const x0 = Math.floor(sx), y0 = Math.floor(sy);
  const fx = smoothstep(sx - x0), fy = smoothstep(sy - y0);
  const a = hash2(x0, y0, seed), b = hash2(x0 + 1, y0, seed);
  const c = hash2(x0, y0 + 1, seed), d = hash2(x0 + 1, y0 + 1, seed);
  return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
}

function mountSpaceSky(
  container,
  { spacing = 9, maxDensity = 0.34, grain = 0.7, mix = 0.5, progressRef = null, avoidRef = null, signal } = {}
) {
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  canvas.style.cssText = "display:block;width:100%;height:100%;";
  container.replaceChildren(canvas);
  const ctx = canvas.getContext("2d");

  const fit = () => {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const r = container.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  fit();
  const ro = new ResizeObserver(fit);
  ro.observe(container);

  const readVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const seed = 48271, grainScale = 12 * grain, shots = [];
  let drift = 0, lastTime = null, stopped = false, rafId = 0;

  const host = container.parentElement || container;
  host.addEventListener("click", (e) => {
    if (REDUCED_MQ().matches) return;
    const rect = canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left, cy = e.clientY - rect.top;
    if (cy < 0 || cy > rect.height) return;
    const spd = 400 + 220 * Math.random(), deg = Math.PI / 180;
    if (Math.random() < 0.75) {
      const fromLeft = Math.random() < 0.5;
      const sx = fromLeft ? -40 : rect.width + 40;
      let ang = (28 + 27 * Math.random()) * deg;
      const dx = Math.abs(cx - sx);
      if (cy - Math.tan(ang) * dx < 10) ang = Math.max(12 * deg, Math.atan((cy - 10) / Math.max(1, dx)));
      shots.push({ x: sx, y: cy - Math.tan(ang) * dx, vx: (fromLeft ? 1 : -1) * Math.cos(ang) * spd, vy: Math.sin(ang) * spd, t: 0, life: 2.4 });
    } else {
      const ang = (28 + 27 * Math.random()) * deg;
      shots.push({ x: cx, y: cy, vx: (Math.random() < 0.5 ? 1 : -1) * Math.cos(ang) * spd, vy: Math.sin(ang) * spd, t: 0, life: 1.6 });
    }
  }, { signal });

  const render = (sec) => {
    if (lastTime === null) lastTime = sec;
    const dt = Math.min(0.1, sec - lastTime);
    lastTime = sec;
    if (!REDUCED_MQ().matches) drift += 0.22 * dt;

    const w = canvas.clientWidth, h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);
    const p = progressRef ? Math.max(0, Math.min(1, progressRef.p)) : 1;
    if (p <= 0 || w < 2 || h < 2) return;

    const threshLow = 0.62 - p * maxDensity * 0.42;
    const threshHi = threshLow + 0.34 - 0.22 * mix;
    const avoid = avoidRef ? avoidRef() : null;
    const inkRgb = readVar("--ink-rgb") || "250, 249, 245";
    const fallbackColor = `rgba(${inkRgb}, 1)`;
    const dotColor = readVar("--space-dot") || fallbackColor;
    const shotColor = readVar("--space-shot") || fallbackColor;

    const ox = (w % spacing) / 2, oy = (h % spacing) / 2;
    const rSmall = 0.15 * spacing, rLarge = 0.267 * spacing, minDim = Math.min(w, h);

    const moonR = Math.min(Math.max(52, 0.115 * minDim), 0.3 * minDim);
    const moonX = Math.max(0.14 * w, 1.1 * moonR), moonY = Math.max(0.3 * h, 1.1 * moonR);
    const cutR = 0.92 * moonR, cutX = moonX + 0.45 * moonR;
    const rimOuter = Math.max(0.12 * moonR, 0.9 * spacing), rimInner = Math.max(0.18 * cutR, 0.9 * spacing);
    const moonHaloSq = (2.2 * moonR) ** 2;

    const satR = Math.min(Math.max(60, 0.15 * minDim), 0.19 * minDim);
    const satX = 0.8 * w, satY = h - 0.66 * satR;
    const ringRx = 1.75 * satR, ringRy = 0.32 * satR, satRim = Math.max(0.1 * satR, 0.9 * spacing);

    const sampleCelestial = (px, py, gx, gy) => {
      const mdx = px - moonX, mdy = py - moonY, mdSq = mdx * mdx + mdy * mdy;
      if (mdSq < moonR * moonR) {
        const cdx = px - cutX, cdSq = cdx * cdx + mdy * mdy;
        if (cdSq >= cutR * cutR) {
          return moonR - Math.sqrt(mdSq) > rimOuter && Math.sqrt(cdSq) - cutR > rimInner ? 2 : 1;
        }
      }
      if (mdSq < moonHaloSq) {
        const rel = Math.sqrt(mdSq) / moonR;
        if (rel < 1.4 || hash2(gx, gy, 12295 ^ seed) > smoothstep((rel - 1.4) / 0.8)) return 0;
      }

      const sdx = px - satX, sdy = py - satY, sDist = Math.sqrt(sdx * sdx + sdy * sdy);
      const rx = 0.949235418 * sdx + 0.314566561 * sdy;
      const ry = -0.314566561 * sdx + 0.949235418 * sdy;
      const ringP = Math.sqrt((rx / ringRx) ** 2 + (ry / ringRy) ** 2);
      const inRing = ringP > 0.8 && ringP < 1.2;
      const ringDot = () => {
        const edge = Math.abs(rx) / ringRx;
        if (edge > 0.9 && hash2(gx, gy, 37191 ^ seed) < ((edge - 0.9) / 0.1) * 0.9) return 0;
        return Math.abs(ringP - 1) < 0.16 ? 2 : 1;
      };
      if (inRing && ry > 0) { const d = ringDot(); if (d) return d; }
      if (ry > 0 && sDist < satR && ringP > 0.66 && ringP < 1.34) return 0;
      if (sDist < satR) {
        const edge = 1 - sDist / satR;
        if (edge < 0.05 && hash2(gx, gy, 1812 ^ seed) > Math.pow(edge / 0.05, 1.4)) return 0;
        if (satR - sDist < satRim) return 1;
        const shade = 0.5 * (-(sdx / satR) * 0.28 - (sdy / satR) * 0.82) + 0.5 + (vnoise2(gx, gy, 2458 ^ seed, 3.1, 0) - 0.5) * 0.35;
        return shade < 0.18 ? 0 : shade > 0.82 ? 2 : 1;
      }
      if (inRing) { const d = ringDot(); if (d) return d; }
      const satHalo = Math.min(sDist / (1.18 * satR), ringP / 1.24);
      if (satHalo < 1.32 && (satHalo < 1 || hash2(gx, gy, 30634 ^ seed) > smoothstep((satHalo - 1) / 0.32))) return 0;
      return -1;
    };

    ctx.fillStyle = dotColor;
    for (let gy = 0, py = oy + spacing / 2; py < h; gy++, py += spacing) {
      for (let gx = 0, px = ox + spacing / 2; px < w; gx++, px += spacing) {
        const depth = 0.2 + (py / h) * 0.8;
        const cel = p > 0.12 ? sampleCelestial(px, py, gx, gy) : -1;
        if (cel === 0 || (cel < 0 && hash2(gx, gy, 170 ^ seed) > 1.15 * p * depth)) continue;

        if (avoid) {
          const distCells = Math.max(
            Math.max(0, Math.max(avoid.left - px, px - (avoid.left + avoid.w))),
            Math.max(0, Math.max(avoid.top + 2 * spacing - py, py - (avoid.top + avoid.h)))
          ) / spacing;
          if (distCells <= 7) {
            const fade = Math.max(0, Math.min(1, (distCells - 1) / 6));
            if (hash2(gx, gy, 3098 ^ seed) > smoothstep(fade)) continue;
          }
        }

        if (cel > 0) {
          ctx.beginPath(); ctx.arc(px, py, cel === 2 ? rLarge : rSmall, 0, Math.PI * 2); ctx.fill();
          continue;
        }

        const band = vnoise2(gx, gy, 273 ^ seed, grainScale, 0);
        const mod = vnoise2(gx, gy, 546 ^ seed, 0.63 * grainScale, 0.5 * drift);
        const field = (0.74 * (band < 0.38
          ? vnoise2(gx / 9, gy / 1.3, 819 ^ seed, 1, drift)
          : band < 0.52 ? vnoise2(gx / 1.3, gy / 9, 1092 ^ seed, 1, drift)
          : band < 0.62 ? vnoise2((gx + gy) / 7, (gx - gy) / 1.4, 1365 ^ seed, 1, drift)
          : vnoise2(gx, gy, 1638 ^ seed, 2.6, drift)) + 0.2 * hash2(gx, gy, 2184 ^ seed)) * (0.12 + 1.15 * Math.pow(mod, 1.5));
        const spark = hash2(gx, gy, 1911 ^ seed);

        if (field < threshLow) {
          if (spark > 0.988) { ctx.beginPath(); ctx.arc(px, py, rSmall * (0.7 + 25 * (spark - 0.988)), 0, Math.PI * 2); ctx.fill(); }
          continue;
        }
        const t = smoothstep((field - threshLow) / Math.max(1e-4, threshHi - threshLow));
        let rad = 0.6 + (rLarge - 0.6) * t;
        if (spark > 0.9985) rad += 1.2 * (0.5 + 0.5 * t);
        if (rad >= 0.45) { ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill(); }
      }
    }

    const snap = (val, base) => base + Math.round((val - base) / spacing) * spacing;
    const baseX = ox + spacing / 2, baseY = oy + spacing / 2;
    ctx.fillStyle = shotColor;
    for (let i = shots.length - 1; i >= 0; i--) {
      const s = shots[i]; s.t += dt;
      if (s.t >= s.life) { shots.splice(i, 1); continue; }
      const env = Math.min(1, s.t / (0.25 * s.life)) * Math.min(1, (s.life - s.t) / (0.4 * s.life));
      const hx = s.x + s.vx * s.t, hy = s.y + s.vy * s.t;
      const mag = Math.hypot(s.vx, s.vy) || 1, ux = s.vx / mag, uy = s.vy / mag;
      let prevX = null, prevY = null;
      for (let k = 0; k < 9; k++) {
        const sx = snap(hx - ux * spacing * k, baseX), sy = snap(hy - uy * spacing * k, baseY);
        if (sx === prevX && sy === prevY) continue;
        prevX = sx; prevY = sy;
        if (sx < -20 || sx > w + 20 || sy < -20 || sy > h + 20) continue;
        if (avoid && sx > avoid.left - spacing && sx < avoid.left + avoid.w + spacing && sy > avoid.top - spacing && sy < avoid.top + avoid.h + spacing) continue;
        const r = (k === 0 ? rLarge : rSmall * (1 - k / 12)) * env;
        if (r >= 0.4) { ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2); ctx.fill(); }
      }
    }
  };

  const frame = (ms) => {
    if (stopped) return;
    render(ms / 1000);
    if (!REDUCED_MQ().matches) rafId = requestAnimationFrame(frame);
  };
  rafId = requestAnimationFrame(frame);
  const stop = () => { stopped = true; cancelAnimationFrame(rafId); ro.disconnect(); };
  signal?.addEventListener("abort", stop);
  return { canvas, stop };
}

/* ==========================================================================
   7. Editorial-Terminal UX Helpers
   ========================================================================== */

function applyTheme(mode, { transition = true, save = true } = {}) {
  const root = document.documentElement;
  if (transition) {
    root.classList.add("theme-switching");
    setTimeout(() => root.classList.remove("theme-switching"), 500);
  }
  if (!mode || mode === "system") {
    delete root.dataset.scheme;
    if (save) try { localStorage.removeItem("claude-dev-theme"); } catch {}
    return;
  }
  root.dataset.scheme = mode;
  if (save) try { localStorage.setItem("claude-dev-theme", mode); } catch {}
}

let toastTimer = 0;
function showToast(message, ms = 1800) {
  let el = document.getElementById("toast");
  if (!el) {
    el = document.createElement("div");
    el.id = "toast";
    el.setAttribute("role", "status");
    document.body.appendChild(el);
  }
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), ms);
}

const SCRAMBLE_GLYPHS = "#[]/\\:;=+*·—_";
function scrambleText(el, { duration = 420 } = {}) {
  const target = el.dataset.scrambleText || el.textContent;
  el.dataset.scrambleText = target;
  if (REDUCED_MQ().matches) return;
  const start = performance.now();
  cancelAnimationFrame(el._scrambleRaf);
  const step = (now) => {
    const p = Math.min(1, (now - start) / duration);
    const done = Math.floor(p * target.length);
    let out = target.slice(0, done);
    for (let i = done; i < target.length; i++) {
      out += target[i] === " " ? " " : SCRAMBLE_GLYPHS[(Math.random() * SCRAMBLE_GLYPHS.length) | 0];
    }
    el.textContent = out;
    if (p < 1) el._scrambleRaf = requestAnimationFrame(step);
    else el.textContent = target;
  };
  el._scrambleRaf = requestAnimationFrame(step);
}

function tabsOneLine(tabsEl, { signal } = {}) {
  tabsEl.classList.add("tabs-fit");
  const wrap = document.createElement("span");
  wrap.className = "tab-more-wrap";
  const moreBtn = document.createElement("button");
  moreBtn.className = "tab"; moreBtn.type = "button"; moreBtn.textContent = "···";
  moreBtn.setAttribute("aria-label", "More categories");
  const menu = document.createElement("div");
  menu.className = "tab-menu";
  wrap.append(moreBtn, menu);
  tabsEl.appendChild(wrap);

  moreBtn.addEventListener("click", (e) => { e.stopPropagation(); wrap.classList.toggle("open"); }, { signal });
  menu.addEventListener("click", () => wrap.classList.remove("open"), { signal });
  document.addEventListener("click", (e) => { if (!wrap.contains(e.target)) wrap.classList.remove("open"); }, { signal });

  const refit = () => {
    while (menu.firstChild) tabsEl.insertBefore(menu.firstChild, wrap);
    wrap.style.display = "none";
    const buttons = () => [...tabsEl.children].filter((el) => el !== wrap && el.tagName === "BUTTON");
    const padR = parseFloat(getComputedStyle(tabsEl).paddingRight) || 0;
    const overflows = () => {
      const b = buttons();
      return b.length && b[b.length - 1].getBoundingClientRect().right > tabsEl.getBoundingClientRect().right - padR + 0.5;
    };
    let guard = 40;
    while (overflows() && guard--) {
      wrap.style.display = "";
      const b = buttons();
      if (!b.length) break;
      menu.insertBefore(b[b.length - 1], menu.firstChild);
    }
  };
  requestAnimationFrame(refit);
  addEventListener("resize", refit, { signal });
  return { refit };
}

function morphHeight(el, mutateFn) {
  if (REDUCED_MQ().matches) { mutateFn(); return; }
  const before = el.getBoundingClientRect().height;
  mutateFn();
  const after = el.getBoundingClientRect().height;
  if (Math.abs(after - before) < 2) return;
  el.style.height = `${before}px`;
  el.style.overflow = "hidden";
  el.style.transition = "height 0.5s var(--ease-out)";
  el.offsetHeight;
  el.style.height = `${after}px`;
  const onEnd = () => {
    el.style.height = ""; el.style.overflow = ""; el.style.transition = "";
    el.removeEventListener("transitionend", onEnd);
  };
  el.addEventListener("transitionend", onEnd);
}

function initDelightWord(word = "clawd", onMatch, { signal } = {}) {
  const target = word.toLowerCase();
  let buf = "";
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.key.length !== 1) return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    buf = (buf + e.key.toLowerCase()).slice(-target.length);
    if (buf === target) { buf = ""; onMatch?.(); }
  }, { signal });
}

function wireCopyButtons(root = document, signal) {
  root.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-copy-target]");
    if (!btn) return;
    const src = document.querySelector(btn.dataset.copyTarget);
    const text = src ? src.textContent : "";
    try { await navigator.clipboard.writeText(text); } catch {}
    btn.setAttribute("data-copied", "");
    setTimeout(() => btn.removeAttribute("data-copied"), 1400);
  }, { signal });
}

function initCommandPalette({ items = [], onSelect, signal } = {}) {
  const overlay = document.createElement("div");
  overlay.className = "pal-overlay";
  overlay.innerHTML = `
    <div class="pal" role="dialog" aria-label="Command palette">
      <div class="pal-bar"><span>FINDER // DRAG TO MOVE</span><button type="button" data-close>[ESC] CLOSE</button></div>
      <div class="pal-prompt"><span>&gt;</span><input class="pal-input" placeholder="Jump to post, theme (light / dark / dracula), or Clawd act..." /></div>
      <div class="pal-list"></div>
      <div class="pal-foot"><span>↑↓ MOVE</span><span>↵ OPEN</span><span>ESC CLOSE</span><span>TYPE "CLAWD" ANYWHERE</span></div>
    </div>
  `;
  document.body.appendChild(overlay);

  const pal = overlay.querySelector(".pal");
  const bar = overlay.querySelector(".pal-bar");
  const input = overlay.querySelector(".pal-input");
  const list = overlay.querySelector(".pal-list");
  let open = false, sel = 0, filtered = items;

  const render = () => {
    const q = input.value.trim().toLowerCase();
    filtered = items.filter((it) => !q || it.name.toLowerCase().includes(q) || (it.kind || "").toLowerCase().includes(q));
    sel = Math.min(sel, Math.max(0, filtered.length - 1));
    list.innerHTML = filtered.length
      ? filtered.map((it, i) => `
          <div class="pal-item ${i === sel ? "sel" : ""}" data-i="${i}">
            <span class="no">${String(i + 1).padStart(2, "0")}</span>
            <span class="nm">${it.name}</span>
            ${it.mins ? `<span class="mins">${it.mins}</span>` : ""}
            <span class="kind">${it.kind || ""}</span>
          </div>`).join("")
      : `<div class="pal-empty">nothing matches — clawd looked everywhere.</div>`;
    list.querySelector(".pal-item.sel")?.scrollIntoView({ block: "nearest" });
  };

  const show = () => {
    open = true; overlay.classList.remove("closing"); overlay.classList.add("open");
    requestAnimationFrame(() => overlay.classList.add("in"));
    input.value = ""; sel = 0; render(); input.focus();
  };
  const hide = () => {
    open = false; overlay.classList.add("closing"); overlay.classList.remove("in"); input.blur();
    setTimeout(() => overlay.classList.remove("open", "closing"), 200);
  };
  const choose = (i) => { const it = filtered[i]; if (!it) return; hide(); onSelect?.(it); };

  bar.addEventListener("pointerdown", (e) => {
    if (e.target.closest("button")) return;
    const rect = pal.getBoundingClientRect();
    pal.classList.add("dragged");
    pal.style.left = `${rect.left}px`; pal.style.top = `${rect.top}px`;
    const ox = e.clientX - rect.left, oy = e.clientY - rect.top;
    const move = (ev) => {
      pal.style.left = `${Math.max(8, Math.min(innerWidth - rect.width - 8, ev.clientX - ox))}px`;
      pal.style.top = `${Math.max(8, Math.min(innerHeight - rect.height - 8, ev.clientY - oy))}px`;
    };
    const up = () => { removeEventListener("pointermove", move); removeEventListener("pointerup", up); };
    addEventListener("pointermove", move); addEventListener("pointerup", up);
  }, { signal });

  input.addEventListener("input", () => { sel = 0; render(); }, { signal });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); sel = Math.min(filtered.length - 1, sel + 1); render(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); sel = Math.max(0, sel - 1); render(); }
    else if (e.key === "Enter") { e.preventDefault(); choose(sel); }
    else if (e.key === "Escape") { e.stopPropagation(); hide(); }
  }, { signal });
  list.addEventListener("click", (e) => { const row = e.target.closest(".pal-item"); if (row) choose(Number(row.dataset.i)); }, { signal });
  overlay.addEventListener("click", (e) => { if (e.target === overlay || e.target.closest("[data-close]")) hide(); }, { signal });
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); open ? hide() : show(); }
    else if (e.key === "Escape" && open) { e.stopImmediatePropagation(); hide(); }
  }, { signal });

  return { show, hide };
}


/* ==========================================================================
   8. Article Reader Rail (Sticky Title, Collapsible TREE, ▓░ Progress, SHARE)
   Reverse-engineered from claude.dev/blog/* (3rqe98x4q1mrr.js & 23i-cj0gt5qc9.js)
   ========================================================================== */

function ensureCopyStack(btn) {
  if (!btn || btn.querySelector(":scope > .cp-stack")) return;
  const idle = document.createElement("span");
  idle.dataset.cp = "idle";
  idle.append(...btn.childNodes);
  const done = document.createElement("span");
  done.dataset.cp = "done";
  done.textContent = "Copied";
  done.setAttribute("aria-hidden", "true");
  const stack = document.createElement("span");
  stack.className = "cp-stack";
  stack.append(idle, done);
  btn.append(stack);
}

const copyTimers = new WeakMap();
function flashCopied(btn, duration = 2000) {
  ensureCopyStack(btn);
  const idle = btn.querySelector(':scope > .cp-stack > [data-cp="idle"]');
  const done = btn.querySelector(':scope > .cp-stack > [data-cp="done"]');
  if (!idle || !done) return;
  btn.dataset.copied = "";
  idle.setAttribute("aria-hidden", "true");
  done.removeAttribute("aria-hidden");
  clearTimeout(copyTimers.get(btn));
  copyTimers.set(
    btn,
    setTimeout(() => {
      delete btn.dataset.copied;
      idle.removeAttribute("aria-hidden");
      done.setAttribute("aria-hidden", "true");
    }, duration)
  );
}

async function copyPlainText(text) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {}
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.cssText = "position:fixed;left:-9999px;top:0;";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

/** Serialize an article DOM subtree into clean Markdown for offline "Copy markdown". */
function extractArticleMarkdown(bodyEl, h1El) {
  const lines = [];
  if (h1El) lines.push(`# ${h1El.textContent.trim()}`, "");
  const walk = (root) => {
    for (const el of root.children) {
      const tag = el.tagName;
      if (tag === "SECTION" || tag === "DIV" || tag === "ARTICLE") {
        if (el.classList.contains("art-code")) {
          const title = el.querySelector(".ch .title, .ch span")?.textContent?.trim() || "";
          const pre = el.querySelector("pre")?.textContent?.trimEnd() || "";
          lines.push("```" + (title.split(".").pop() || ""), pre, "```", "");
        } else {
          walk(el);
        }
      } else if (tag === "H2") lines.push(`## ${el.textContent.trim()}`, "");
      else if (tag === "H3") lines.push(`### ${el.textContent.trim()}`, "");
      else if (tag === "H4") lines.push(`#### ${el.textContent.trim()}`, "");
      else if (tag === "P") lines.push(el.textContent.trim(), "");
      else if (tag === "BLOCKQUOTE") lines.push(`> ${el.textContent.trim().replace(/\n+/g, "\n> ")}`, "");
      else if (tag === "UL" || tag === "OL") {
        [...el.children].forEach((li, i) => {
          lines.push(`${tag === "OL" ? `${i + 1}.` : "-"} ${li.textContent.trim()}`);
        });
        lines.push("");
      }
    }
  };
  if (bodyEl) walk(bodyEl);
  return lines.join("\n").trim() + "\n";
}

/**
 * Wire claude.dev's full sticky article sidebar:
 *  - Auto-built TREE TOC from h2/h3 with collapsible .subs accordions (0fr <-> 1fr)
 *  - Live 28-char ASCII shade progress bar (▓ filled + ░ remaining + 02%)
 *  - Mobile 1px #topProg hairline bar
 *  - Sticky #railTitle handoff reveal once #h1 scrolls past the top
 *  - Bottom-pinned SHARE links (X.com, LinkedIn, Email, Copy URL, Copy markdown)
 */
function initArticleRail({
  bodyEl = document.getElementById("body"),
  treeEl = document.getElementById("tree"),
  progEl = document.getElementById("prog"),
  topProgEl = document.getElementById("topProg"),
  railTitleEl = document.getElementById("railTitle"),
  h1El = document.getElementById("h1"),
  shX = document.getElementById("shX"),
  shLi = document.getElementById("shLi"),
  shMail = document.getElementById("shMail"),
  shCopy = document.getElementById("shCopy"),
  shMd = document.querySelector("a[data-copy-page], button[data-copy-page]"),
  barWidth = 28,
  markdownSource = null,
  signal,
} = {}) {
  if (!bodyEl) return { update() {} };

  const escapeHtml = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const headings = [...bodyEl.querySelectorAll("h2, h3")];
  headings.forEach((h) => {
    if (!h.id) {
      h.id = (h.textContent || "").trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
    }
  });

  const isSub = (i) => headings[i]?.tagName === "H3";
  if (treeEl && headings.length) {
    const existingLabels = new Map([...treeEl.querySelectorAll("a")].map((a) => [a.getAttribute("href"), a.lastChild?.textContent ?? ""]));
    treeEl.innerHTML = headings
      .map((h, i) => {
        const raw = h.textContent || "";
        const label = isSub(i) ? raw : (existingLabels.get(`#${h.id}`) || raw);
        const link = `<a href="#${escapeHtml(h.id)}" data-i="${i}" class="${isSub(i) ? "sub" : ""}"><span class="br">&#9492;</span>${escapeHtml(label)}</a>`;
        return isSub(i)
          ? `${isSub(i - 1) ? "" : '<div class="subs"><div>'}${link}${isSub(i + 1) ? "" : "</div></div>"}`
          : link;
      })
      .join("");
  }

  const subGroups = treeEl ? [...treeEl.querySelectorAll(".subs")] : [];
  const links = treeEl ? [...treeEl.querySelectorAll("a")] : [];

  const scrollToHeading = (el) => {
    el.closest("[data-reveal]")?.classList.add("is-in");
    el.scrollIntoView({ behavior: REDUCED_MQ().matches ? "auto" : "smooth", block: "start" });
  };

  links.forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      const target = headings[Number(a.dataset.i || 0)];
      if (target) {
        scrollToHeading(target);
        try { history.pushState(null, "", `#${target.id}`); } catch {}
      }
    }, { signal });
  });

  if (location.hash) {
    const target = document.getElementById(location.hash.slice(1));
    if (target && headings.includes(target)) setTimeout(() => scrollToHeading(target), 150);
  }

  const update = () => {
    const maxScroll = bodyEl.getBoundingClientRect().bottom + scrollY - innerHeight;
    const ratio = Math.max(0, Math.min(1, scrollY / Math.max(1, maxScroll)));
    const filled = Math.round(barWidth * ratio);
    if (topProgEl) topProgEl.style.width = `${100 * ratio}%`;
    if (progEl) {
      progEl.innerHTML = `<b>${"▓".repeat(filled)}</b>${"░".repeat(barWidth - filled)}<span class="pct">${String(Math.round(100 * ratio)).padStart(2, "0")}%</span>`;
    }

    let activeIdx = 0;
    headings.forEach((h, i) => {
      if (h.getBoundingClientRect().top < 0.4 * innerHeight) activeIdx = i;
    });
    links.forEach((a, i) => a.classList.toggle("on", i === activeIdx));
    const activeLink = links[activeIdx];
    subGroups.forEach((grp) => {
      const parentLink = grp.previousElementSibling;
      const open = parentLink === activeLink || (activeLink && grp.contains(activeLink));
      grp.classList.toggle("open", !!open);
      parentLink?.setAttribute("aria-expanded", String(!!open));
    });
    if (railTitleEl && h1El) {
      railTitleEl.classList.toggle("on", h1El.getBoundingClientRect().bottom < 0);
    }
  };

  addEventListener("scroll", update, { passive: true, signal });
  addEventListener("resize", update, { passive: true, signal });
  update();

  // Share intents
  const pageUrl = location.href;
  const pageTitle = document.title;
  if (shX) shX.href = `https://twitter.com/intent/tweet?text=${encodeURIComponent(pageTitle)}&url=${encodeURIComponent(pageUrl)}`;
  if (shLi) shLi.href = `https://www.linkedin.com/sharing/share-offsite/?url=${encodeURIComponent(pageUrl)}`;
  if (shMail) shMail.href = `mailto:?subject=${encodeURIComponent(pageTitle)}&body=${encodeURIComponent(pageUrl)}`;

  if (shCopy) {
    ensureCopyStack(shCopy);
    shCopy.addEventListener("click", async (e) => {
      e.preventDefault();
      if (await copyPlainText(location.href)) flashCopied(shCopy);
      else showToast("Copy failed");
    }, { signal });
  }

  if (shMd) {
    ensureCopyStack(shMd);
    let cachedMdPromise = null;
    const getMd = () => {
      if (typeof markdownSource === "function") return Promise.resolve(markdownSource());
      if (typeof markdownSource === "string") return Promise.resolve(markdownSource);
      const href = shMd.getAttribute("href");
      if (href && href !== "#" && location.protocol !== "file:") {
        cachedMdPromise ??= fetch(href).then((r) => {
          if (!r.ok) throw Error(`${href}: ${r.status}`);
          return r.text();
        }).catch((err) => { cachedMdPromise = null; throw err; });
        return cachedMdPromise;
      }
      return Promise.resolve(extractArticleMarkdown(bodyEl, h1El));
    };
    const prefetch = () => { if (shMd.getAttribute("href") && location.protocol !== "file:") getMd().catch(() => {}); };
    shMd.addEventListener("pointerenter", prefetch, { signal });
    shMd.addEventListener("focus", prefetch, { signal });
    shMd.addEventListener("click", async (e) => {
      if (e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      try {
        const md = await getMd();
        const ok = await copyPlainText(md);
        if (ok) flashCopied(shMd);
        else showToast("Copy failed");
      } catch {
        const fallback = extractArticleMarkdown(bodyEl, h1El);
        if (await copyPlainText(fallback)) flashCopied(shMd);
        else showToast("Copy failed");
      }
    }, { signal });
  }

  return { update, headings, links };
}

/** Smooth Up/Down arrow scrolling (340px step) outside form inputs. */
function initKeyboardScroll(stepPx = 340, { signal } = {}) {
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
    const behavior = REDUCED_MQ().matches ? "auto" : "smooth";
    if (e.key === "ArrowDown") { e.preventDefault(); window.scrollBy({ top: stepPx, behavior }); }
    else if (e.key === "ArrowUp") { e.preventDefault(); window.scrollBy({ top: -stepPx, behavior }); }
  }, { signal });
}

/** Auto-scaling monospace ASCII art banner (from claude.dev/terminal/). */
function mountAsciiBanner(container, { art, color = "var(--ink)", label = "ASCII Banner" } = {}) {
  container.classList.add("ascii-banner");
  if (!container.getAttribute("role")) {
    container.setAttribute("role", "img");
    container.setAttribute("aria-label", label);
  }
  const pre = document.createElement("pre");
  pre.setAttribute("aria-hidden", "true");
  pre.textContent = art;
  pre.style.color = color;
  container.replaceChildren(pre);

  const lines = art.split("\n");
  const maxCols = Math.max(...lines.map((l) => l.length));
  const lh = Math.round(14 * (/[█▓░▒▄▀]/.test(art) ? 1.06 : 1.45));
  pre.style.fontSize = "14px";
  pre.style.lineHeight = `${lh}px`;

  const redraw = () => {
    const w = container.clientWidth;
    if (!w) return;
    const scale = Math.min(1, w / (0.6 * maxCols * 14));
    pre.style.transform = `translateY(-50%) scale(${scale})`;
    const h = Math.round(lh * (lines.length + 1) * scale);
    if (Math.abs(container.getBoundingClientRect().height - h) > 2) container.style.height = `${h}px`;
  };
  redraw();
  const ro = new ResizeObserver(redraw);
  ro.observe(container);
  document.fonts?.ready?.then(redraw);
  return { redraw, stop: () => ro.disconnect() };
}

  global.ClaudeDev = {
    PIXELGRAMS,
    compileAsciiFrame,
    compileHexFrame,
    compileFrame,
    createPixelgramSVG,
    animatePixelgram,
    wireRowPixelgrams,
    pickGazeSector,
    buildGazeMap,
    pickGazeFrame,
    mountNavMascot,
    mountEdgePatrol,
    spawnPageWalker,
    mountFloatingAstro,
    mountSpaceSky,
    applyTheme,
    showToast,
    scrambleText,
    tabsOneLine,
    morphHeight,
    initDelightWord,
    wireCopyButtons,
    initCommandPalette,
    flashCopied,
    extractArticleMarkdown,
    initArticleRail,
    initKeyboardScroll,
    mountAsciiBanner,
  };
})(typeof window !== "undefined" ? window : globalThis);
