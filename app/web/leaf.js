const el = id => document.getElementById(id);
const names = {
  Apple: "Яблоня", Blueberry: "Голубика", "Cherry (including sour)": "Вишня или черешня",
  "Corn (maize)": "Кукуруза", Grape: "Виноград", Orange: "Апельсин", Peach: "Персик",
  "Pepper, bell": "Сладкий перец", Potato: "Картофель", Raspberry: "Малина",
  Soybean: "Соя", Squash: "Тыква", Strawberry: "Земляника", Tomato: "Томат",
  healthy: "Здоровый лист", "Apple scab": "Парша", "Black rot": "Черная гниль",
  "Cedar apple rust": "Ржавчина яблони", "Powdery mildew": "Мучнистая роса",
  "Cercospora leaf spot Gray leaf spot": "Серая пятнистость листьев",
  "Common rust": "Обыкновенная ржавчина", "Northern Leaf Blight": "Северный гельминтоспориоз",
  "Esca (Black Measles)": "Эска", "Leaf blight (Isariopsis Leaf Spot)": "Пятнистость листьев",
  "Haunglongbing (Citrus greening)": "Позеленение цитрусовых",
  "Bacterial spot": "Бактериальная пятнистость", "Early blight": "Альтернариоз",
  "Late blight": "Фитофтороз", "Leaf scorch": "Ожог листьев", "Leaf Mold": "Листовая плесень",
  "Septoria leaf spot": "Септориоз", "Spider mites Two-spotted spider mite": "Паутинный клещ",
  "Target Spot": "Мишеневидная пятнистость", "Tomato Yellow Leaf Curl Virus": "Вирус желтой курчавости листьев",
  "Tomato mosaic virus": "Вирус мозаики томата"
};

let selected, reference, previewURL;
function reset() {
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = selected = reference = null;
  el("photo").removeAttribute("src");
  el("file").value = "";
  el("examples").hidden = el("drop").hidden = false;
  el("selection").hidden = el("preview").hidden = el("output").hidden = el("error").hidden = true;
}

function fail(message) {
  el("error").textContent = message;
  el("error").hidden = false;
}

function selectPhoto(file, label) {
  reset();
  if (!file || !["image/jpeg", "image/png"].includes(file.type)) return fail("Нужно фото в формате JPEG или PNG.");
  if (file.size > 10 * 1024 * 1024) return fail("Размер файла превышает 10 МиБ.");
  selected = file;
  reference = label;
  previewURL = URL.createObjectURL(file);
  el("photo").src = previewURL;
  el("filename").textContent = file.name;
  el("drop").hidden = el("examples").hidden = true;
  el("preview").hidden = el("selection").hidden = false;
  return true;
}

function showResult(data) {
  const plant = names[data.plant] || data.plant;
  const condition = names[data.condition] || data.condition;
  el("plant").textContent = plant;
  el("condition").textContent = condition;
  el("percent").textContent = data.confidence.toLocaleString("ru", {style: "percent", maximumFractionDigits: 1});
  el("bar").value = data.confidence;
  el("timing").textContent = "Проверка №" + data.id + " · " + data.inference_ms.toLocaleString("ru") + " мс";
  el("reference").hidden = !reference;
  if (reference) {
    const match = reference === plant + " · " + condition;
    el("reference").classList.toggle("miss", !match);
    el("reference").textContent = match ? "Прогноз совпал с разметкой PlantVillage."
      : "Модель ошиблась. В PlantVillage указано: " + reference;
  }
  el("selection").hidden = true;
  el("output").hidden = false;
}

async function analyze() {
  if (!selected || el("analyze").disabled) return;
  el("error").hidden = true;
  el("analyze").textContent = "Проверяем…";
  el("analyze").disabled = el("reset").disabled = true;
  const form = new FormData();
  form.append("file", selected);
  try {
    const response = await fetch("/forward", {method: "POST", body: form});
    const result = await response.json();
    if (!response.ok) return fail(result.detail || "Ошибка обработки фото.");
    showResult(result);
  } catch {
    fail("Нет ответа от сервиса. Попробуйте еще раз.");
  } finally {
    el("analyze").disabled = el("reset").disabled = false;
    el("analyze").textContent = "Проверить лист";
  }
}

el("drop").onclick = () => el("file").click();
el("file").onchange = event => selectPhoto(event.target.files[0]);
el("analyze").onclick = analyze;
el("reset").onclick = el("again").onclick = reset;
el("drop").ondragover = event => {
  event.preventDefault();
  el("drop").classList.add("over");
};
el("drop").ondragleave = () => el("drop").classList.remove("over");
el("drop").ondrop = event => {
  event.preventDefault();
  el("drop").classList.remove("over");
  selectPhoto(event.dataTransfer.files[0]);
};
for (const sample of document.querySelectorAll(".samples button")) {
  sample.onclick = async () => {
    const img = sample.querySelector("img");
    try {
      const response = await fetch(img.src);
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (selected) return;
      const file = new File([blob], img.src.split("/").pop(), {type: blob.type});
      if (selectPhoto(file, sample.dataset.label)) await analyze();
    } catch {
      fail("Не удалось загрузить пример.");
    }
  };
}

fetch("/health").then(response => {
  if (!response.ok) throw new Error();
  el("status").classList.add("ready");
  el("status").textContent = "Сервис готов";
}).catch(() => { el("status").textContent = "Сервис недоступен"; });
