import { lazy, Suspense, useEffect, useState } from "react";
import { useRoute } from "./lib/router";
import { TopBar } from "./components/TopBar";
import { CommandPalette } from "./components/CommandPalette";
import { BrowseView } from "./views/browse/BrowseView";
import { MessagesView } from "./views/MessagesView";
import { SearchView } from "./views/SearchView";
import { StatusView } from "./views/StatusView";
import { ReplayView } from "./views/ReplayView";

// deck.gl is large; load the map on demand.
const MapView = lazy(() => import("./views/map/MapView"));

export function App() {
  const route = useRoute();
  const [palette, setPalette] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPalette((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  let body;
  switch (route.view) {
    case "browse":
      body = <BrowseView route={route} />;
      break;
    case "messages":
      body = <MessagesView route={route} />;
      break;
    case "search":
      body = <SearchView route={route} />;
      break;
    case "map":
      body = (
        <Suspense fallback={<div className="view-loading">Loading map…</div>}>
          <MapView />
        </Suspense>
      );
      break;
    case "status":
      body = <StatusView />;
      break;
    default:
      body = <ReplayView route={route} />;
  }

  return (
    <div className="app">
      <TopBar view={route.view} onOpenPalette={() => setPalette(true)} />
      <main className="main">{body}</main>
      {palette && <CommandPalette onClose={() => setPalette(false)} />}
    </div>
  );
}
