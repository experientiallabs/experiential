import { createRoot } from "react-dom/client";
import { CrewApp } from "./CrewApp.js";

// The page is shared with the classic app; its title names the variant in the window and the Dock.
document.title = "Exp Desktop Crew";
createRoot(document.getElementById("root")!).render(<CrewApp />);
