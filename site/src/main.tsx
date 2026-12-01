import { render } from "preact";
import "./styles/index.css";
import { App } from "./App";
import { installWindowFetchCache } from "./lib/dataCache";

installWindowFetchCache();

const root = document.getElementById("app");
if (root) {
  render(<App />, root);
}
