// Ön yüz, sağ/alt yüz ve ince ayrıntılar. Tüm şekillerde ışık sol üstten gelir.
const shapes = {
  bottle: [29, 64, "M7 12V5Q7 2 10 2H19Q22 2 22 5V12L26 18V58Q26 62 22 62H7Q3 62 3 58V18Z",
    "M20 13L25 19V58Q25 61 21 61H7V57H20ZM7 8H22V12H7Z", "M7 12H22M4 22H25M4 50H25M8 26V42"],
  notebook: [76, 39, "M2 6Q21 0 38 7Q54 0 74 6V36Q52 31 38 37Q24 31 2 36Z",
    "M38 7Q54 0 74 6V36Q52 31 38 37Z", "M38 7V36M8 12Q21 9 31 13M8 18Q21 15 29 19M46 13Q55 10 67 12M46 19L60 17M54 4V15L57 12L60 15V4"],
  case: [35, 29, "M3 9Q3 3 10 3H25Q32 3 32 9V18Q32 26 24 26H11Q3 26 3 18Z",
    "M28 12H32V19Q31 26 24 26H11L7 23H23Q28 22 28 18Z", "M3 12H32M16 16H19"],
  headphones: [56, 51, "M5 31V24A23 22 0 0 1 51 24V31H46V24A18 17 0 0 0 10 24V31ZM12 24Q18 23 18 28V44Q18 49 12 48Q2 46 2 36Q2 26 12 24ZM44 24Q38 23 38 28V44Q38 49 44 48Q54 46 54 36Q54 26 44 24Z",
    "M12 25V48H17V25ZM39 25V48H44V25Z", "M11 26V46M45 26V46M5 19H10M46 19H51"],
  gamepad: [64, 39, "M3 28L8 11Q12 0 23 5L26 7H38L41 5Q52 0 56 11L61 28Q62 38 54 36L43 26H21L10 36Q1 38 3 28Z",
    "M6 36L20 22H44L60 32L56 36L43 26H21L10 36Z", "M13 15H23M18 10V20M46 11v1M42 15v1M50 15v1M46 19v1M27 20h2M35 20h2"],
  wallet: [43, 30, "M3 8Q3 5 7 5L33 2V6H38Q40 6 40 8V26Q40 28 38 28H7Q3 28 3 23Z",
    "M4 23H37V7H40V27H6ZM40 13H29V21H40Z", "M4 7H33M40 13H30A4 4 0 0 0 30 21H40M31 17h1M9 11h8"],
  watch: [29, 50, "M8 2H21L23 16Q32 25 23 34L21 48H8L6 34Q-2 25 6 16Z",
    "M9 35H21V47H9Z", "M24 25A10 10 0 1 0 4 25A10 10 0 1 0 24 25M14 18V25L19 28M12 8h4M12 42h4"],
  laptop: [96, 57, "M9 47V6Q9 3 13 3H83Q87 3 87 6V47L94 52L91 55H5L2 52Z",
    "M14 8H82V42H14ZM2 52H94L91 55H5Z", "M9 47H87M40 51H56M14 42V8H82V42ZM21 23L30 14M28 24L34 18"],
  phone: [28, 49, "M3 7Q3 2 8 2H20Q25 2 25 7V42Q25 47 20 47H8Q3 47 3 42Z",
    "M21 3L25 7V42Q25 47 20 47H8L4 43H21Z", "M11 6H17M11 42H17M8 23L16 15"],
  tablet: [52, 63, "M3 7Q3 2 8 2H44Q49 2 49 7V56Q49 61 44 61H8Q3 61 3 56Z",
    "M44 3L49 7V56Q49 61 44 61H8L4 56H44Z", "M8 8H44V54H8ZM23 58H29M15 30L29 16M21 32L29 24"],
  key: [42, 26, "M20 10H38L40 14L36 19L32 15L28 19L25 16H20A10 10 0 1 1 20 10Z",
    "M21 13H39L36 18L32 15L28 19L25 16H20Z", "M13 13a3 3 0 1 0-6 0a3 3 0 1 0 6 0M24 10h9"],
  cup: [44, 36, "M4 6H31L30 10H35Q42 10 41 17Q40 25 28 25L26 33H9ZM30 14L29 21Q37 20 37 15Z",
    "M25 7H31L26 33H9L8 29H21Z", "M5 10H30M10 15L12 24"],
  pen: [53, 15, "M2 12L10 6L48 2L51 8L12 13Z", "M12 10L50 5L51 8L12 13Z", "M10 6L12 13M42 3L44 9M30 3L41 2"],
  bag: [60, 66, "M21 10Q21 2 30 2Q39 2 39 10Q52 12 54 30L57 57Q57 63 51 63H9Q3 63 3 57L6 30Q8 12 21 10Z",
    "M36 10Q52 12 54 30L57 57Q57 63 51 63H9L6 58H48L45 27Q44 16 36 10Z",
    "M21 10H39M12 30Q12 16 27 16Q42 16 42 30M12 38H43V51Q43 55 39 55H16Q12 55 12 51ZM13 43H42M20 43V47"],
  glasses: [56, 23, "M2 6Q16 3 25 7L31 7Q40 3 54 6L51 15Q43 25 34 17L31 11H25L22 17Q13 25 5 15Z",
    "M5 12Q13 18 23 12L21 18Q12 24 5 15ZM33 12Q42 18 52 12L50 17Q41 24 34 17Z", "M25 7V11M31 7V11M3 7L9 2M53 7L47 2"],
  keyboard: [94, 27, "M6 3H88L92 23L89 25H5L2 23Z", "M3 20H91L92 23L89 25H5L2 23Z",
    "M10 8H67M9 13H68M74 8H84M74 13H85M28 17H56M15 7v7M23 7v7M31 7v7M39 7v7M47 7v7M55 7v7M63 7v7"],
  mouse: [29, 34, "M3 16Q3 2 14 2Q26 2 26 16V19Q26 32 14 32Q3 32 3 19Z",
    "M19 3Q26 6 26 16V19Q26 32 14 32L7 29Q22 29 22 16Z", "M3 15H26M14 3V15M14 7V10"],
  mic: [40, 59, "M9 13A11 11 0 1 1 31 13V24A11 11 0 1 1 9 24ZM17 42H23V52H33V56H7V52H17Z",
    "M26 5Q31 7 31 13V24Q31 36 19 35Q26 32 26 24Z", "M3 21V25A17 17 0 0 0 37 25V21M10 13H16M10 19H16M10 25H16M24 13H30M24 19H30M24 25H30"],
  remote: [23, 51, "M3 6Q3 2 7 2H16Q20 2 20 6V45Q20 49 16 49H7Q3 49 3 45Z",
    "M16 3L20 6V45Q20 49 16 49H7L4 45H16Z", "M8 8h1M16 18a5 5 0 1 0-10 0a5 5 0 1 0 10 0M8 29h1M14 29h1M8 34h1M14 34h1M8 39h1M14 39h1"],
  tag: [40, 39, "M3 12L13 2H33Q37 2 37 6V33Q37 37 33 37H7Q3 37 3 33Z", "M33 3L37 6V33Q37 37 33 37H7L4 33H33Z", "M11 11h1"],
};

export function svg(tag, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

function drawing(width, height, front, edge, detail, stretch = false) {
  const node = svg("svg", {
    viewBox: `0 0 ${width} ${height}`, width, height,
    "aria-hidden": "true", focusable: "false", preserveAspectRatio: stretch ? "none" : "xMidYMax meet",
  });
  for (const [d, layer] of [[front, "face"], [edge, "edge"], [detail, "ink"]]) {
    if (d) node.append(svg("path", { d, class: layer, "fill-rule": "evenodd", "vector-effect": "non-scaling-stroke" }));
  }
  return node;
}

export function objectDrawing(type, name) {
  if (type === "other") type = "tag";
  const node = drawing(...(shapes[type] ?? shapes.tag));
  if (type === "tag") {
    const text = svg("text", { x: 20, y: 28, "text-anchor": "middle" });
    text.textContent = Array.from(name ?? "")[0]?.toLocaleUpperCase("tr-TR") ?? "";
    node.append(text);
  }
  return node;
}

export function bookSpine(horizontal) {
  const node = horizontal
    ? drawing(150, 34, "M5 2H145Q148 2 148 5V29Q148 32 145 32H5Q2 32 2 29V5Q2 2 5 2Z",
      "M2 26H148V30H2Z", "M9 3V31M14 3V31M138 3V31", true)
    : drawing(32, 100, "M5 2H27Q30 2 30 5V95Q30 98 27 98H5Q2 98 2 95V5Q2 2 5 2Z",
      "M25 3H29V97H25Z", "M3 8H29M3 12H29M3 92H29", true);
  node.classList.add("binding");
  // Sırtın boyalı kenarları bağlantının sınırlarına değsin.
  node.setAttribute("viewBox", horizontal ? "0 2 150 30" : "0 2 32 96");
  return node;
}

export function microphone() {
  return drawing(24, 24, "M8 6A4 4 0 0 1 16 6V11A4 4 0 0 1 8 11Z", "", "M5 10V11A7 7 0 0 0 19 11V10M12 18V22M8 22H16");
}

export function mediaDrawing(source) {
  const detail = source === "video"
    ? "M13 3V37M47 3V37M4 11H13M4 20H13M4 29H13M47 11H56M47 20H56M47 29H56M26 12L38 20L26 28Z"
    : "M4 30L19 16L33 30L42 21L56 33M42 11a4 4 0 1 1-8 0a4 4 0 1 1 8 0";
  return drawing(60, 40, "M4 3H56V37H4Z", "M5 32H55V36H5Z", detail);
}

export function roomWindow() {
  const node = svg("svg", { viewBox: "0 0 144 92", width: 144, height: 92, "aria-hidden": "true", class: "window" });
  node.append(
    svg("rect", { class: "sky", x: 5, y: 3, width: 134, height: 82 }),
    svg("circle", { class: "sun", cx: 103, cy: 30, r: 14 }),
    svg("path", { class: "moon", d: "M111 15a16 16 0 1 0 7 28A18 18 0 0 1 111 15Z" }),
    svg("path", { class: "stars", d: "M24 22h6m-3-3v6M49 42h7m-3-4v8M34 65h4m-2-2v4M111 59h6m-3-3v6M85 21h4m-2-2v4" }),
    svg("path", { class: "face", d: "M4 2H140V86H4ZM9 7V82H69V7ZM75 7V82H135V7ZM1 85H143V90H1Z",
      "fill-rule": "evenodd" }),
  );
  return node;
}

export function risers(width, height, levels) {
  const node = svg("svg", { class: "risers", "aria-hidden": "true", width: "100%", height: "100%" });
  const x = width - 5;
  const y = levels[0];
  node.append(svg("path", { class: "ink", d: `M5 ${y}V${height}M${x} ${y}V${height}` }));
  for (const top of levels) {
    node.append(svg("rect", { class: "face", x: 2, y: top, width: width - 4, height: 5, rx: 1 }));
  }
  return node;
}

// Tabla, sırt ve ayaklar ayrı uzar. Aradaki alanı gerçek bağlantıların yüksekliği belirler.
const backs = {
  chair: ["M35 80L26 11Q25 3 34 3H166Q175 3 174 11L165 80H156L159 36H41L44 80Z", "M29 27H171L169 36H30Z", "M69 36V79M100 36V79M131 36V79"],
  bed: ["M3 80V9Q3 3 12 3H188Q197 3 197 9V80Z", "M9 80V50H191V80Z", "M12 79L17 46Q19 40 26 40H88Q95 40 96 49V79M104 79V49Q105 40 112 40H174Q181 40 183 46L188 79"],
  sofa: ["M12 79V20Q12 4 28 4H172Q188 4 188 20V79Z", "M12 65H188V79H12Z", "M100 5V70M60 34h1M140 34h1"],
};
export function back(type) {
  return backs[type] ? drawing(200, 80, ...backs[type], true) : null;
}

const fronts = {
  tvstand: ["M2 2H198V10H2ZM7 10H193V48H7Z", "M61 15H139V43H61ZM8 43H192V48H8Z", "M55 10V43M145 10V43M61 29H139M24 23H38M162 23H176M78 36H120"],
  wardrobe: ["M5 2H195V12H5ZM10 12H190V172H10Z", "M180 12H190V172H10V163H180Z", "M100 12V163M89 77V98M111 77V98M11 132H180M78 147H89M111 147H122"],
  desk: ["M2 6H198V18H2ZM132 18H187V41H132Z", "M3 13H197V18H3ZM182 19H187V41H182Z", "M148 28H168M2 6L10 1H190L198 6"],
  coffeetable: ["M2 6L12 1H188L198 6V15H2Z", "M3 7H197V14H3Z", "M2 6H198"],
  stool: ["M3 9Q3 3 16 3H184Q197 3 197 9V17H3Z", "M4 12H196V17H4Z", "M12 8H188"],
  chair: ["M12 6Q12 2 24 2H176Q188 2 188 6V18H12Z", "M13 12H187V17H13Z", "M12 11H188"],
  bed: ["M3 2H197V29H3Z", "M4 20H196V29H4Z", "M3 20H197M52 2V20M60 2V20"],
  sofa: ["M3 3H197V30H3Z", "M4 20H196V29H4Z", "M4 19H196M100 3V19M21 3V19M179 3V19"],
  floor: ["M0 1H200V7H0Z", "M0 5H200V7H0Z", ""],
  wallshelf: ["M2 2H198V12H2ZM28 12H36V34H28ZM164 12H172V34H164Z", "M3 8H197V12H3Z", "M36 30L56 12M164 30L144 12"],
  nightstand: ["M3 2H197V10H3ZM10 10H190V70H10Z", "M178 11H190V70H178Z", "M10 40H190M88 23H112M88 53H112"],
};
export function front(type) {
  if (type === "shelf") return drawing(200, 14, "M0 1H200V14H0Z", "M1 9H199V13H1Z", "", true);
  const paths = fronts[type] ?? ["M2 2H198V14H2Z", "M3 9H197V14H3Z", ""];
  const height = { desk: 43, coffeetable: 16, bed: 31, sofa: 32, nightstand: 72, tvstand: 50, wardrobe: 174, floor: 8, wallshelf: 36 }[type] ?? 20;
  return drawing(200, height, ...paths, true);
}

export function legs(type) {
  if (type === "floor" || type === "wallshelf") return drawing(200, 80, "", "", "", true);
  const angled = type === "chair" || type === "stool";
  return drawing(200, 80, angled ? "M33 1H43L28 79H18ZM157 1H167L182 79H172Z" :
    "M11 1H20V79H11ZM180 1H189V79H180Z", "", angled ? "M28 53H172" : "", true);
}
