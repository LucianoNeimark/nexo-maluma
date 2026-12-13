// Approximate city centers for the local map, never device coordinates.
const inCountry = (country, ...rows) => rows.map(([name,lat,lon])=>({name,country,lat,lon}))

export const cities = [
  ...inCountry("Argentina",
    ["Buenos Aires",-34.604,-58.382], ["Córdoba",-31.42,-64.19], ["Rosario",-32.95,-60.66],
    ["Mendoza",-32.89,-68.85], ["La Plata",-34.92,-57.95], ["Mar del Plata",-38,-57.55],
    ["San Miguel de Tucumán",-26.83,-65.22], ["Salta",-24.79,-65.41], ["Santa Fe",-31.63,-60.7],
    ["San Carlos de Bariloche",-41.13,-71.31], ["Neuquén",-38.95,-68.06], ["San Juan",-31.54,-68.53],
    ["San Luis",-33.3,-66.34], ["Posadas",-27.37,-55.9], ["Corrientes",-27.47,-58.83],
    ["Resistencia",-27.45,-58.99], ["Paraná",-31.73,-60.53], ["Bahía Blanca",-38.72,-62.27],
    ["San Salvador de Jujuy",-24.19,-65.3], ["San Fernando del Valle de Catamarca",-28.47,-65.79],
    ["La Rioja",-29.41,-66.86], ["Santiago del Estero",-27.78,-64.26], ["Formosa",-26.18,-58.18],
    ["Santa Rosa",-36.62,-64.29], ["Río Cuarto",-33.12,-64.35], ["Tandil",-37.32,-59.14],
    ["Río Gallegos",-51.62,-69.22], ["Ushuaia",-54.8,-68.3], ["Comodoro Rivadavia",-45.86,-67.48],
    ["Puerto Madryn",-42.77,-65.04], ["Viedma",-40.81,-63], ["Rawson",-43.3,-65.1],
    ["San Isidro",-34.47,-58.52], ["Tigre",-34.42,-58.58], ["Vicente López",-34.53,-58.48]),
  ...inCountry("Uruguay",["Montevideo",-34.91,-56.16],["Punta del Este",-34.96,-54.95],
    ["Colonia del Sacramento",-34.47,-57.84],["Salto",-31.39,-57.97]),
  ...inCountry("Chile",["Santiago",-33.45,-70.67],["Valparaíso",-33.05,-71.62],
    ["Viña del Mar",-33.02,-71.55],["Concepción",-36.83,-73.05],["Antofagasta",-23.65,-70.4]),
  ...inCountry("Paraguay",["Asunción",-25.28,-57.64],["Ciudad del Este",-25.51,-54.61]),
  ...inCountry("Bolivia",["La Paz",-16.5,-68.15],["Santa Cruz de la Sierra",-17.78,-63.18],
    ["Cochabamba",-17.39,-66.16],["Sucre",-19.05,-65.26]),
  ...inCountry("Brazil",["São Paulo",-23.55,-46.63],["Rio de Janeiro",-22.91,-43.17],
    ["Florianópolis",-27.59,-48.55],["Porto Alegre",-30.03,-51.23],["Curitiba",-25.43,-49.27],
    ["Brasília",-15.79,-47.88],["Salvador",-12.97,-38.5],["Recife",-8.06,-34.88],
    ["Belo Horizonte",-19.92,-43.94],["Fortaleza",-3.73,-38.52],["Manaus",-3.12,-60.02]),
  ...inCountry("Peru",["Lima",-12.05,-77.04],["Arequipa",-16.4,-71.54],["Cusco",-13.52,-71.97]),
  ...inCountry("Ecuador",["Quito",-0.18,-78.47],["Guayaquil",-2.19,-79.89],["Cuenca",-2.9,-79]),
  ...inCountry("Colombia",["Bogotá",4.71,-74.07],["Medellín",6.25,-75.56],
    ["Cali",3.45,-76.53],["Cartagena",10.39,-75.48],["Barranquilla",10.99,-74.81]),
  ...inCountry("Venezuela",["Caracas",10.48,-66.9],["Maracaibo",10.64,-71.61]),
  ...inCountry("Mexico",["Mexico City",19.43,-99.13],["Guadalajara",20.67,-103.35],
    ["Monterrey",25.69,-100.32],["Puebla",19.04,-98.21],["Cancún",21.16,-86.85],
    ["Mérida",20.97,-89.62],["Tijuana",32.51,-117.04],["Querétaro",20.59,-100.39]),
  ...inCountry("Panama",["Panama City",8.98,-79.52]),
  ...inCountry("Costa Rica",["San José",9.93,-84.09]),
  ...inCountry("Nicaragua",["Managua",12.11,-86.24]),
  ...inCountry("El Salvador",["San Salvador",13.69,-89.22]),
  ...inCountry("Honduras",["Tegucigalpa",14.07,-87.19]),
  ...inCountry("Guatemala",["Guatemala City",14.63,-90.51]),
  ...inCountry("Cuba",["Havana",23.11,-82.37]),
  ...inCountry("Dominican Republic",["Santo Domingo",18.49,-69.93]),
  ...inCountry("Puerto Rico",["San Juan",18.47,-66.11]),
  ...inCountry("United States",["New York",40.71,-74.01],["San Francisco",37.77,-122.42],
    ["Miami",25.76,-80.19],["Seattle",47.61,-122.33],["Chicago",41.88,-87.63],
    ["Los Angeles",34.05,-118.24],["Austin",30.27,-97.74],["Boston",42.36,-71.06],
    ["Denver",39.74,-104.99],["Washington, DC",38.91,-77.04],["Atlanta",33.75,-84.39]),
  ...inCountry("Canada",["Toronto",43.65,-79.38],["Vancouver",49.28,-123.12],["Montréal",45.5,-73.57]),
  ...inCountry("Spain",["Madrid",40.42,-3.7],["Barcelona",41.39,2.17],["Valencia",39.47,-0.38],["Málaga",36.72,-4.42]),
  ...inCountry("Portugal",["Lisbon",38.72,-9.14],["Porto",41.15,-8.61]),
  ...inCountry("United Kingdom",["London",51.51,-0.13],["Manchester",53.48,-2.24],["Edinburgh",55.95,-3.19]),
  ...inCountry("Ireland",["Dublin",53.35,-6.26]),
  ...inCountry("France",["Paris",48.86,2.35],["Lyon",45.76,4.84]),
  ...inCountry("Italy",["Rome",41.9,12.5],["Milan",45.46,9.19]),
  ...inCountry("Germany",["Berlin",52.52,13.4],["Munich",48.14,11.58],["Frankfurt",50.11,8.68]),
  ...inCountry("Netherlands",["Amsterdam",52.37,4.9]),
  ...inCountry("Switzerland",["Zürich",47.38,8.54]),
  ...inCountry("Sweden",["Stockholm",59.33,18.07]),
  ...inCountry("Poland",["Warsaw",52.23,21.01]),
  ...inCountry("Ukraine",["Kyiv",50.45,30.52]),
  ...inCountry("Turkey",["Istanbul",41.01,28.98]),
  ...inCountry("United Arab Emirates",["Dubai",25.2,55.27]),
  ...inCountry("India",["Bengaluru",12.97,77.59],["Mumbai",19.08,72.88],["New Delhi",28.61,77.21]),
  ...inCountry("Singapore",["Singapore",1.29,103.85]),
  ...inCountry("Thailand",["Bangkok",13.76,100.5]),
  ...inCountry("Indonesia",["Jakarta",-6.21,106.85]),
  ...inCountry("China",["Beijing",39.9,116.41],["Shanghai",31.23,121.47],["Hong Kong",22.32,114.17]),
  ...inCountry("Japan",["Tokyo",35.68,139.69],["Osaka",34.69,135.5]),
  ...inCountry("South Korea",["Seoul",37.57,126.98]),
  ...inCountry("Egypt",["Cairo",30.04,31.24]),
  ...inCountry("Morocco",["Casablanca",33.57,-7.59]),
  ...inCountry("Nigeria",["Lagos",6.52,3.38]),
  ...inCountry("Kenya",["Nairobi",-1.29,36.82]),
  ...inCountry("South Africa",["Cape Town",-33.92,18.42],["Johannesburg",-26.2,28.05]),
  ...inCountry("Australia",["Sydney",-33.87,151.21],["Melbourne",-37.81,144.96],["Brisbane",-27.47,153.03]),
  ...inCountry("New Zealand",["Auckland",-36.85,174.76])
]

const normalize = s => s.normalize("NFD").replace(/\p{M}/gu,"").toLowerCase().trim()
const aliases = {Brazil:"brasil",Spain:"espana","United States":"usa us","United Kingdom":"uk",
  "Mexico City":"cdmx ciudad de mexico","Buenos Aires":"caba","New York":"nyc"}
const keywords = cities.map(c => normalize([c.name,c.country,aliases[c.name],aliases[c.country]].join(" ")))

const countries = typeof Intl.DisplayNames === "function" ? new Intl.DisplayNames(["en"], {type:"region"}) : null
const radians = degrees => degrees * Math.PI / 180

// Haversine distance, evaluated against the bundled catalog only.
function nearestCity(lat, lon) {
  let nearest, limit = 30
  for (const city of cities) {
    const a = Math.sin(radians(city.lat-lat)/2)**2 +
      Math.cos(radians(lat))*Math.cos(radians(city.lat))*Math.sin(radians(city.lon-lon)/2)**2
    const km = 12742 * Math.asin(Math.sqrt(Math.min(a,1)))
    if(km <= limit) { nearest = city; limit = km }
  }
  return nearest
}

export function estimatedPlace(location) {
  if(!location) return
  const {lat,lon,source,name,country} = location
  if(!Number.isFinite(lat) || Math.abs(lat)>90 || !Number.isFinite(lon) || Math.abs(lon)>180) return
  if(source === "timezone" && typeof name === "string" && name.trim() &&
     typeof country === "string" && /^[a-z]{2}$/i.test(country)) {
    const code = country.toUpperCase()
    return {lat,lon,source,name,country:countries?.of(code) || code}
  }
  if(source === "device") {
    const y = +lat.toFixed(1), x = +lon.toFixed(1)
    const nearby = nearestCity(y,x)
    return {lat:y,lon:x,source,name:nearby ? "Near "+nearby.name : "Device area",country:nearby?.country || ""}
  }
}

export const placeName = place => [place.name,place.country].filter(Boolean).join(", ")
export const placeSource = place => place.source === "timezone" ? "Time zone estimate" :
  place.source === "device" ? "Approximate device location" : "Manual location"

export const canLocate = () => ["127.0.0.1","localhost","[::1]"].includes(location.hostname) &&
  window.isSecureContext && !!navigator.geolocation

export function locateDevice() {
  return new Promise((resolve,reject)=>{
    if(!canLocate()) return reject()
    navigator.geolocation.getCurrentPosition(({coords})=>{
      const place = estimatedPlace({lat:coords.latitude,lon:coords.longitude,source:"device"})
      if(place) resolve(place)
      else reject()
    },reject,{enableHighAccuracy:false,maximumAge:300000,timeout:8000})
  })
}

export function pickCity(nodeName, current, onPick, local = false) {
  document.getElementById("places-dialog")?.close()
  const dialog = document.createElement("dialog")
  dialog.id = "places-dialog"
  dialog.setAttribute("aria-labelledby","places-title")
  dialog.setAttribute("aria-describedby","places-hint")
  dialog.innerHTML = '<div class="places-head"><h2 id="places-title">Set node city</h2>'+
    '<button class="bare" type="button" aria-label="Close"><svg class="icon" aria-hidden="true"><use href="/icons.svg#X"/></svg></button></div>'+
    '<p id="places-hint">Choose a city for this map. Your selection stays in this tab.</p>'+
    '<div class="places-summary"><span></span><button type="button" id="places-remove">Remove city</button></div>'+
    '<div id="places-device" hidden><button type="button">Use device location</button>'+
    '<p role="status">With your permission, this tab uses coordinates rounded to one decimal place. Nexo never sends them to the server.</p></div>'+
    '<div id="places-browse"><label for="places-search">Search by city or country</label>'+
    '<input id="places-search" type="search" autocomplete="off" autofocus aria-controls="places-results" placeholder="Buenos Aires, Brazil, Tokyo…">'+
    '<p id="places-count" role="status"></p><div id="places-results" role="group" aria-label="Matching cities"></div></div>'+
    '<form hidden autocomplete="off"><label>City<input name="city" maxlength="64" required></label>'+
    '<label>Country<input name="country" maxlength="64" required></label>'+
    '<div class="places-coords"><label>Latitude<input name="lat" type="number" min="-90" max="90" step="any" placeholder="-34.604" required></label>'+
    '<label>Longitude<input name="lon" type="number" min="-180" max="180" step="any" placeholder="-58.382" required></label></div>'+
    '<button class="primary" type="submit">Set city</button></form>'+
    '<button id="places-custom" type="button">Enter a different city</button>'
  const $ = selector => dialog.querySelector(selector)
  const search = $("#places-search"), results = $("#places-results"), form = $("form")
  $("#places-title").textContent = "Set city for "+nodeName
  $(".places-summary span").textContent = current ? placeSource(current)+" · "+placeName(current) : "No city selected"
  $("#places-remove").hidden = !current || !!current.source
  const choose = city => { dialog.close(); onPick(city) }
  $("#places-remove").onclick = ()=>choose(null)
  if(local && canLocate()) {
    $("#places-device").hidden = false
    $("#places-device button").onclick = async e=>{
      const button = e.currentTarget
      button.disabled = true
      $("#places-device p").textContent = "Checking this device’s approximate location…"
      try {
        const place = await locateDevice()
        if(dialog.open) choose(place)
      } catch(error) {
        button.disabled = false
        $("#places-device p").textContent = error?.code === 1 ?
          "Location access denied. Check your browser permissions or choose a city." :
          "Location unavailable. Try again or choose a city."
      }
    }
  }
  $(".bare").onclick = ()=>dialog.close()
  dialog.onclose = ()=>dialog.remove()
  function render() {
    const words = normalize(search.value).split(/[\s,]+/)
    const matches = cities.filter((_,i)=>words.every(word=>keywords[i].includes(word)))
    $("#places-count").textContent = matches.length === 0 ? "No matches. You can enter a city below." :
      matches.length === 1 ? "1 city" : matches.length+" cities"
    results.replaceChildren(...matches.map((city,i)=>{
      const button = document.createElement("button")
      button.type = "button"
      button.tabIndex = i ? -1 : 0
      button.textContent = city.name
      const country = document.createElement("span")
      country.textContent = city.country
      button.append(country)
      if(current?.name === city.name && current.country === city.country) button.setAttribute("aria-current","true")
      button.onclick = ()=>choose(city)
      return button
    }))
    results.scrollTop = 0
  }
  search.oninput = render
  search.onkeydown = e=>{
    if(e.isComposing) return
    if(e.key === "ArrowDown") { e.preventDefault(); results.firstElementChild?.focus() }
    if(e.key === "Enter" && search.value.trim()) { e.preventDefault(); results.firstElementChild?.click() }
  }
  results.onkeydown = e=>{
    if(e.key === "ArrowDown") { e.preventDefault(); e.target.nextElementSibling?.focus() }
    if(e.key === "ArrowUp") { e.preventDefault(); (e.target.previousElementSibling || search).focus() }
  }
  $("#places-custom").onclick = e=>{
    form.hidden = !form.hidden
    $("#places-browse").hidden = !form.hidden
    e.currentTarget.textContent = form.hidden ? "Enter a different city" : "Back to city search"
    const next = form.hidden ? search : form.elements.city
    next.focus()
  }
  form.onsubmit = e=>{
    e.preventDefault()
    const {city,country,lat,lon} = form.elements
    for(const input of [city,country]) {
      if(!input.value.trim()) { input.value = ""; input.reportValidity(); return }
    }
    if(form.reportValidity()) choose({name:city.value.trim(), country:country.value.trim(),
      lat:lat.valueAsNumber, lon:lon.valueAsNumber})
  }
  render()
  document.body.append(dialog)
  dialog.showModal()
}
