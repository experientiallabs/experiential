import { createRoot } from "react-dom/client";
import { CrewApp } from "./CrewApp.js";
import { installCompositionGuard } from "../ui/composition-guard.js";

// The page is shared with the classic app; its title names the variant in the window and the Dock.
document.title = "Exp Desktop Crew";
installCompositionGuard();
createRoot(document.getElementById("root")!).render(<CrewApp />);
