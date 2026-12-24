/** The pages around the viewer: the gallery, the upload, and the progress of a room. */

interface GalleryRoom {
  id: string;
  title: string;
  credit: string | null;
  credit_url: string | null;
}
interface Site {
  uploads: boolean;
  max_video_bytes: number;
  demo: "downloading" | "ready" | "failed" | null;
  rooms: GalleryRoom[];
}
interface Status {
  title: string;
  state: "queued" | "working" | "waiting" | "ready" | "failed";
  step: string | null;
  error: string | null;
  ahead: number;
}
/** A room uploaded from this browser. `owner` is the secret that allows deleting it. */
interface OwnRoom {
  id: string;
  title: string;
  owner: string;
}

const find = <T extends Element = HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
const STORED = "worldscan-rooms";
const STEPS: [string, string][] = [
  ["frames", "Choose the sharpest frames"],
  ["cameras", "Work out where the camera was"],
  ["packing", "Pack the photos for training"],
];

function ownRooms(): OwnRoom[] {
  try {
    const rooms: unknown = JSON.parse(localStorage.getItem(STORED) ?? "[]");
    return Array.isArray(rooms) ? rooms : [];
  } catch {
    return [];
  }
}
const remember = (rooms: OwnRoom[]) => localStorage.setItem(STORED, JSON.stringify(rooms));
const forget = (id: string) => remember(ownRooms().filter((room) => room.id !== id));

/** The reason the server gives, in words. */
function reason(body: string): string {
  try {
    const { detail } = JSON.parse(body);
    if (typeof detail === "string") return detail;
  } catch {
    // Not from WorldScan, for instance a proxy: use the general message.
  }
  return "That did not work. Check your connection and try again.";
}

/** Send a file and show the progress, which `fetch` cannot report. */
function send(method: string, url: string, file: File, bar: HTMLProgressElement, owner = ""): Promise<string> {
  bar.hidden = false;
  return new Promise<string>((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) bar.value = event.loaded / event.total;
    };
    request.onload = () =>
      request.status < 300 ? resolve(request.responseText) : reject(new Error(reason(request.responseText)));
    request.onerror = () => reject(new Error(reason("")));
    request.open(method, url);
    request.setRequestHeader("Content-Type", "application/octet-stream");
    if (owner) request.setRequestHeader("X-Owner", owner);
    request.send(file);
  }).finally(() => (bar.hidden = true));
}

async function remove(room: OwnRoom): Promise<boolean> {
  if (!confirm(`Delete “${room.title}” for everyone? This cannot be undone.`)) return false;
  const reply = await fetch(`/api/rooms/${room.id}`, { method: "DELETE", headers: { "X-Owner": room.owner } });
  if (!reply.ok && reply.status !== 404) {
    alert(reason(await reply.text()));
    return false;
  }
  forget(room.id);
  return true;
}

function card(room: GalleryRoom): HTMLLIElement {
  const item = document.createElement("li");
  const link = document.createElement("a");
  link.className = "open";
  link.href = `/s/${room.id}/`;
  const image = new Image();
  image.src = `/api/rooms/${room.id}/preview.jpg`;
  image.alt = "";
  const title = document.createElement("span");
  title.textContent = room.title;
  link.append(image, title);
  item.append(link);
  if (room.credit) {
    const credit = document.createElement("p");
    credit.className = "credit";
    const source = document.createElement(room.credit_url ? "a" : "span");
    source.textContent = room.credit;
    if (source instanceof HTMLAnchorElement) source.href = room.credit_url!;
    credit.append(source);
    item.append(credit);
  }
  return item;
}

function showOwn(): void {
  const rooms = ownRooms();
  find("#mine").hidden = !rooms.length;
  find("#own").replaceChildren(
    ...rooms.map((room) => {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = `/s/${room.id}/`;
      link.textContent = room.title;
      const button = document.createElement("button");
      button.className = "quiet";
      button.textContent = "Delete";
      button.ariaLabel = `Delete ${room.title}`;
      button.onclick = async () => (await remove(room)) && showOwn();
      item.append(link, button);
      return item;
    }),
  );
}

/** Shows the rooms, and the example room as soon as the server has downloaded it. */
function showGallery(site: Site): void {
  find("#rooms").replaceChildren(...site.rooms.map(card));
  const loading = site.demo === "downloading";
  find("#none").hidden = site.rooms.length > 0 && !loading;
  if (loading) find("#none").textContent = "An example room is being downloaded (390 MB). It will appear here by itself.";
  else if (site.demo === "failed" && !site.rooms.length)
    find("#none").textContent = "The example room could not be downloaded. Restart the site to try again.";
  else find("#none").textContent = "No room has been published here yet.";
  if (!loading) return;
  setTimeout(async () => {
    const reply = await fetch("/api/site").catch(() => undefined);
    showGallery(reply?.ok ? await reply.json() : site);
  }, 3000);
}

async function home(): Promise<void> {
  find("#home").hidden = false;
  showOwn();
  const reply = await fetch("/api/site").catch(() => undefined);
  if (!reply?.ok) {
    find("#none").textContent = "The rooms could not be loaded. Reload the page to try again.";
    find("#none").hidden = false;
    return;
  }
  const site: Site = await reply.json();
  showGallery(site);
  find("#upload").hidden = !site.uploads;
  const button = find<HTMLButtonElement>("#form button");
  find("#form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const problem = find("#problem");
    const title = find<HTMLInputElement>("#title").value.trim();
    const file = find<HTMLInputElement>("#video").files?.[0];
    problem.textContent = "";
    if (!title || !file) return void (problem.textContent = "Give the room a name and choose a video.");
    if (file.size > site.max_video_bytes)
      return void (problem.textContent = `The video is too large. The limit is ${site.max_video_bytes / 2 ** 20} MB.`);
    button.disabled = true;
    try {
      const url = `/api/rooms?title=${encodeURIComponent(title)}`;
      const { id, owner } = JSON.parse(await send("POST", url, file, find("#sent")));
      remember([{ id, title, owner }, ...ownRooms()]);
      location.href = `/s/${id}/`;
    } catch (error) {
      problem.textContent = (error as Error).message;
    } finally {
      button.disabled = false;
    }
  });
}

function describe(room: Status, own: boolean): string {
  if (room.state === "queued")
    return room.ahead ? `Waiting for ${room.ahead} other room${room.ahead > 1 ? "s" : ""}.` : "Starting…";
  if (room.state === "working") return "Being made. This takes several minutes. You can close this page and come back.";
  if (room.state === "failed") return room.error ?? "Something went wrong.";
  return own ? "The cameras were found. The room now has to be trained." : "This room is not finished yet.";
}

function progress(id: string): void {
  find("#status").hidden = false;
  const own = ownRooms().find((room) => room.id === id);
  const now = find("#now");
  find("#manage").hidden = !own;
  find("#delete").onclick = async () => {
    if (own && (await remove(own))) location.href = "/";
  };

  const update = async (): Promise<void> => {
    const reply = await fetch(`/api/rooms/${id}`).catch(() => undefined);
    if (reply?.status === 404) {
      find("#name").textContent = "No room here";
      now.textContent = "It was deleted, or the address is wrong.";
      find("#manage").hidden = true;
      forget(id);
      return;
    }
    if (!reply?.ok) {
      now.textContent = "The site does not answer. Trying again…";
      return void setTimeout(update, 5000);
    }
    const room: Status = await reply.json();
    if (room.state === "ready") return location.reload(); // the same address now gives the viewer
    document.title = `${room.title} · WorldScan`;
    find("#name").textContent = room.title;
    const text = describe(room, !!own);
    if (now.textContent !== text) now.textContent = text; // said once by screen readers
    const active = STEPS.findIndex(([key]) => key === room.step);
    find("#steps").hidden = active < 0;
    find("#steps").replaceChildren(
      ...STEPS.map(([, label], index) => {
        const item = document.createElement("li");
        item.textContent = label;
        item.className = index < active ? "done" : index === active ? "active" : "";
        if (index === active) item.ariaCurrent = "step";
        return item;
      }),
    );
    find("#train").hidden = room.state !== "waiting" || !own;
    if (room.state !== "failed") setTimeout(update, 2000);
  };
  void update();
  if (own) training(own);
}

function training({ id, owner }: OwnRoom): void {
  const button = find<HTMLButtonElement>("#bundle");
  const trouble = find("#trouble");
  button.onclick = async () => {
    button.disabled = true;
    trouble.textContent = "";
    find("#fetched").textContent = "Preparing the download…";
    try {
      // Not a plain link: the secret would then be part of the address.
      const reply = await fetch(`/api/rooms/${id}/bundle.zip`, { headers: { "X-Owner": owner } });
      if (!reply.ok) throw new Error(reason(await reply.text()));
      const link = document.createElement("a");
      link.href = URL.createObjectURL(await reply.blob());
      link.download = "bundle.zip";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
    } catch (error) {
      trouble.textContent = (error as Error).message;
    } finally {
      find("#fetched").textContent = "";
      button.disabled = false;
    }
  };
  const input = find<HTMLInputElement>("#result");
  input.onchange = async () => {
    const file = input.files?.[0];
    if (!file) return;
    input.disabled = true;
    trouble.textContent = "";
    try {
      await send("PUT", `/api/rooms/${id}/result`, file, find("#returned"), owner);
    } catch (error) {
      trouble.textContent = (error as Error).message;
    } finally {
      input.value = "";
      input.disabled = false;
    }
  };
}

const address = /^\/s\/([\w-]+)\/?$/.exec(location.pathname)?.[1];
if (address) progress(address);
else void home();
