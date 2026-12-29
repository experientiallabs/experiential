import { createRoot } from "react-dom/client";
import { App } from "./App.js";
import { applyLocale } from "./locale/use-locale.js";

applyLocale();
createRoot(document.getElementById("root")!).render(<App />);
