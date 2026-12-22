import { createRoot } from "react-dom/client";
import { App } from "./App.js";
import { applyLocale } from "./crew/locales/use-locale.js";
import { installCompositionGuard } from "./ui/composition-guard.js";

applyLocale();
installCompositionGuard();
createRoot(document.getElementById("root")!).render(<App />);
