import { createRoot } from "react-dom/client";
import { App } from "./App.js";
import { applyLocale } from "./crew/locales/use-locale.js";

applyLocale();
createRoot(document.getElementById("root")!).render(<App />);
