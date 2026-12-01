import { useEffect, useRef, useState } from "preact/hooks";
import { dataUrl } from "../lib/dataCache";
import { formatHash } from "../lib/router";
import { STORY_CHAPTERS } from "../lib/searchIndex";
import type { GraphCatalog, RouteState, ViewId } from "../lib/types";
import { getFiguresRegistry } from "../widgets/figures/registerAll";
import GPUStackExplain from "../widgets/explain/explain.js";

interface Props {
  catalog: GraphCatalog | null;
  highlightTerm: string | null;
  isSecondaryPane?: boolean;
  onNavigate: (route: Partial<RouteState> & { view: ViewId }) => void;
}

export function StoryView({ catalog, highlightTerm, isSecondaryPane = false, onNavigate }: Props) {
  const articleRef = useRef<HTMLElement>(null);
  const [activeChapter, setActiveChapter] = useState(STORY_CHAPTERS[0].id);

  const varCount = catalog ? catalog.counts.variables.toLocaleString("en-US") : "1,323";
  const eqCount = catalog ? catalog.counts.equations.toLocaleString("en-US") : "768";

  useEffect(() => {
    const root = articleRef.current;
    if (!root) return;

    // Mount all 9 interactive Story figures
    const figures = getFiguresRegistry();
    figures.mountAll(root);

    // Initialize the 38-term / 37-SVG visual explainers
    if (GPUStackExplain && typeof GPUStackExplain.init === "function") {
      GPUStackExplain.init(root, { dataUrl: dataUrl("explainers.json") });
    }

    // Track active chapter for the sticky left rail
    let observer: IntersectionObserver | null = null;
    if (typeof IntersectionObserver !== "undefined") {
      const sections = Array.from(root.querySelectorAll<HTMLElement>("section.story-section"));
      observer = new IntersectionObserver(
        (entries) => {
          const visible = entries
            .filter((e) => e.isIntersecting)
            .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
          if (visible.length > 0 && visible[0].target.id) {
            setActiveChapter(visible[0].target.id);
          }
        },
        { rootMargin: "-15% 0px -65% 0px", threshold: 0.01 }
      );
      for (const sec of sections) observer.observe(sec);
    }

    return () => {
      observer?.disconnect();
      if (GPUStackExplain && typeof GPUStackExplain.close === "function") {
        GPUStackExplain.close();
      }
    };
  }, []);

  useEffect(() => {
    if (!highlightTerm || !articleRef.current) return;
    const match = articleRef.current.querySelector<HTMLElement>(
      `.term[data-term="${CSS.escape(highlightTerm)}"]`
    );
    if (match) {
      match.scrollIntoView({ behavior: "smooth", block: "center" });
      setTimeout(() => {
        if (GPUStackExplain && typeof GPUStackExplain.open === "function") {
          GPUStackExplain.open(match);
        }
      }, 220);
    }
  }, [highlightTerm]);

  function scrollToChapter(id: string) {
    const el = articleRef.current?.querySelector(`#${CSS.escape(id)}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
      setActiveChapter(id);
    }
  }

  return (
    <div class="story-shell">
      <aside class="story-rail" aria-label="Story chapters">
        <p class="story-rail-title">Chapters</p>
        <ol class="story-rail-list">
          {STORY_CHAPTERS.map((ch) => (
            <li key={ch.id}>
              <a
                href={`#${ch.id}`}
                class={`story-rail-link ${activeChapter === ch.id ? "is-active" : ""}`}
                onClick={(e) => {
                  e.preventDefault();
                  scrollToChapter(ch.id);
                }}
              >
                <span class="story-rail-num">{ch.num}</span>
                <span>{ch.title}</span>
              </a>
            </li>
          ))}
        </ol>
      </aside>

      <article class="story-article" id="story" ref={articleRef}>
        <header class="story-head">
          {isSecondaryPane ? (
            <h2 style={{ fontSize: "clamp(24px, 3vw, 34px)", margin: "0 0 14px", lineHeight: 1.18 }}>
              Where does the cost of training an AI model come from?
            </h2>
          ) : (
            <h1>Where does the cost of training an AI model come from?</h1>
          )}
          <p class="story-lede">
            I'm Cuper. People usually explain AI training with "more GPUs, more data, more money." It's true, and it never told me anything, so I followed that sentence down until it hit something physical: what the money buys, what the GPUs are doing, and what decides how fast they can do it. This is what I found. Hover or tap any underlined word for a quick picture of what it means.
          </p>
        </header>

        <section class="story-section" id="story-1">
          <h2>Why does training need so many GPUs?</h2>
          <figure class="figure">
            <div class="figure-slot" data-figure="hook-gpu-hours" />
            <figcaption>Try different numbers of GPUs. The work stays the same; only the wait changes.</figcaption>
          </figure>
          <p>
            A large model has to read trillions of <span class="term" data-term="token">tokens</span>, and for each one it does a fixed amount of arithmetic per <span class="term" data-term="parameters">parameter</span>. Meta reports that Llama 3.1 405B took about 31 million <span class="term" data-term="gpu-hour">GPU-hours</span>. On a single <span class="term" data-term="gpu">GPU</span> that would be roughly 3,500 years, so they spread it across about 16,000 at once and finished in months.
          </p>
          <p>
            Everything after this is about what that crowd of GPUs costs, and which parts of the cost are worth worrying about.
          </p>
        </section>

        <section class="story-section" id="story-2">
          <h2>What is the cost made of?</h2>
          <figure class="figure">
            <div class="figure-slot" data-figure="cost-ladder" />
            <figcaption>One number, followed down. Click a step to see what it depends on.</figcaption>
          </figure>
          <p>
            Start with the <span class="term" data-term="cost-per-token">cost of training on one token</span> and keep asking what it's made of. Part of it is the GPUs, part is electricity, and part is the hardware slowly wearing out (<span class="term" data-term="amortization">amortization</span>, if you want the accounting word).
          </p>
          <p>
            GPU time depends on how much math the training needs and how fast the GPUs do it. The math works out to about <span class="term" data-term="6nd">6 operations per parameter per token</span>. GPU speed depends on the chip, the chip depends on how small its <span class="term" data-term="transistor">transistors</span> are, and that depends on the light used to print them.
          </p>
          <p data-testid="story-registry-counts">
            I wrote each of those links down as an <span class="term" data-term="equation-units">equation with units</span> and connected them. The map has <span class="mono">{varCount}</span> quantities and <span class="mono">{eqCount}</span> equations, from the electricity bill down to that light, and you can pick any number in it and see what sits underneath.
          </p>
          <p class="go-deeper">
            <a
              href={formatHash({ view: "reference" })}
              onClick={(e) => {
                e.preventDefault();
                onNavigate({ view: "reference" });
              }}
            >
              Browse all {eqCount} equations in Reference
            </a>
          </p>
        </section>

        <section class="story-section" id="story-3">
          <h2>What actually moves the bill?</h2>
          <figure class="figure">
            <div class="figure-slot" data-figure="drivers" data-src={dataUrl("drivers.json")} />
            <figcaption>Each input nudged between half and double its usual value. Bars show how much of the change in cost each one causes.</figcaption>
          </figure>
          <p>
            Once everything was connected, most of the map turned out to collapse into one short line: the math per token, divided by how fast your GPUs really run, times what an hour of GPU costs you. The chip's <span class="term" data-term="peak-speed">speed on paper</span>, the share of that speed you actually get, and the size of the model move the cost by the same amount, because each one shows up in that line exactly once. After those comes how long you keep the hardware before replacing it.
          </p>
          <p>
            The share of speed you actually get is called <span class="term" data-term="mfu">MFU</span>, and it's the one I underestimated. The spec sheet number is a ceiling. Meta reports about 40 percent for Llama 3, and that counts as good.
          </p>
          <p>
            Electricity was the surprise. For a 7 billion parameter model trained on 2 trillion tokens with 1,024 <span class="term" data-term="h100">H100s</span>, the <span class="term" data-term="electricity">power bill</span>, cooling included (<span class="term" data-term="pue">PUE</span>), comes to about 7.4 percent of the cost. I first wrote 6 percent; checking every price against 2026 sources, using measured server power and counting the building separately moved it. At the industrial electricity prices of different places, with the calculator's other defaults (5.5-year server life, PUE 1.2), the same run goes from about 5 percent (New Mexico average) to about 16 percent (California average). The rest is expensive hardware gradually becoming old hardware.
          </p>
          <p class="go-deeper">
            <a
              href={formatHash({ view: "calculator" })}
              onClick={(e) => {
                e.preventDefault();
                onNavigate({ view: "calculator" });
              }}
            >
              Try your own numbers in the Calculator
            </a>
          </p>
        </section>

        <section class="story-section" id="story-4">
          <h2>How is the chip made, and does it matter here?</h2>
          <figure class="figure">
            <div class="figure-slot" data-figure="lithography" />
            <figcaption>Shorter light and wider-angle optics print finer lines. Try both kinds of light.</figcaption>
          </figure>
          <p>
            I went further down than the cost needed. Chips are printed with light through a stencil, a process called <span class="term" data-term="lithography">lithography</span>. The newest machines use <span class="term" data-term="euv">extreme ultraviolet</span> light with a <span class="term" data-term="wavelength">wavelength</span> of 13.5 nanometers. The finest line they can print is roughly the wavelength divided by how wide an angle the optics gather light from (the <span class="term" data-term="numerical-aperture">numerical aperture</span>), times a constant called <span class="term" data-term="k1">k1</span>. That one relation explains decades of the industry chasing shorter light and wider optics.
          </p>
          <p>
            For a while my map went all the way down to protons, neutrons and quarks. None of it changes the bill, because everything below the chip reaches the cost through a single number, how fast the GPU is, and that number is already on the spec sheet. The deep layers were curiosity, not cost. I removed the quarks and kept this one layer, because it's worth knowing.
          </p>
        </section>

        <section class="story-section" id="story-5">
          <h2>How close does the map get to real training runs?</h2>
          <figure class="figure">
            <div class="figure-slot" data-figure="accuracy" data-src={dataUrl("published-runs.json")} />
            <figcaption>27 published training runs. Toggle between the full map and the one-line rule and watch the dots not move.</figcaption>
          </figure>
          <p>
            I checked the Calculator against 27 <span class="term" data-term="published-runs">published training runs</span> (Llama, Pythia, BLOOM, OLMo and others), using only what the papers report about model size, data and hardware. It usually lands within about a fifth of the GPU time they report.
          </p>
          <p>
            A <span class="term" data-term="rule-of-thumb">one-line rule of thumb</span> does exactly as well: 6 operations per parameter per token, divided by about 40 percent of the GPU's top speed. All that machinery ends up where one line of arithmetic ends up. It was a little deflating, and it was the most useful thing the map taught me: for time and cost, the hard part isn't the equations, it's knowing how efficiently a real run uses its GPUs.
          </p>
          <p>
            Energy and money I couldn't check fairly. Published energy figures are mostly hours multiplied by the GPU's rated power, and published costs are hours multiplied by a rental price, so there's nothing independent to compare against.
          </p>
          <p class="go-deeper">
            <a
              href={formatHash({ view: "calculator" })}
              onClick={(e) => {
                e.preventDefault();
                onNavigate({ view: "calculator" });
              }}
            >
              Open the Calculator
            </a>
          </p>
        </section>

        <section class="story-section" id="story-6">
          <h2>Can a training run survive flaky datacenters?</h2>
          <figure class="figure">
            <div class="figure-slot" data-figure="flaky-sites" />
            <figcaption>Three ways to train across two sites when one keeps going down. Schematic, not data.</figcaption>
          </figure>
          <p>
            Large training runs stay in one <span class="term" data-term="datacenter">building</span> because the GPUs talk to each other constantly. I wanted to see what happens if you spread a run across sites that go down now and then. I don't have a datacenter, so I trained a very small model on my laptop's GPU and simulated the sites and the outages around it.
          </p>
          <p>
            I wrote a controller that changed how the sites stayed in sync based on what it could observe. It lost to the plain option, where each site trains on its own and they <span class="term" data-term="weight-averaging">average their weights</span> every 8 steps. The plain option also beat keeping the sites in perfect <span class="term" data-term="sync-training">lockstep</span>, which looked like a discovery for about a day. A rerun on fresh <span class="term" data-term="seed">seeds</span> explained it: averaging smooths out the jitter that comes from training at a fixed <span class="term" data-term="learning-rate">learning rate</span>. That effect is already known, and ordinary training with a <span class="term" data-term="ema">running average</span> of its weights did even better.
          </p>
          <p>
            Letting the surviving site keep training through an <span class="term" data-term="outage-rollback">outage</span>, instead of rolling both back to the last <span class="term" data-term="checkpoint">save</span>, did a few percent less work and learned about 1 percent worse. Whether that trade is worth it depends on what your time costs. One thing I didn't expect: the GPU's <span class="term" data-term="power-reading">power sensor</span> only refreshed every half second, not every 20 milliseconds as I asked, so the first batch of energy measurements went in the bin.
          </p>
          <p class="go-deeper">
            <a
              href={formatHash({ view: "lab" })}
              onClick={(e) => {
                e.preventDefault();
                onNavigate({ view: "lab" });
              }}
            >
              Open the Lab
            </a>
          </p>
        </section>

        <section class="story-section" id="story-heatwave">
          <h2>What is a forecast worth to a GPU cluster?</h2>
          <p>
            A training run doesn't draw power like a kettle. Inside every step the GPUs compute, then wait on each other, then compute again, and every <span class="term" data-term="checkpoint">save</span> is a dip. Over hours, jobs start and stop. The building heats up and the cooling answers late. The grid's price and <span class="term" data-term="carbon-intensity">carbon</span> swing on their own schedule. I wanted to know what a forecast of all that is worth when you act on it, so I built a small project called Heatwave on top of this one.
          </p>
          <p data-hw="forecast.series forecast.elsayed.timestral_28m forecast.elsayed.best_classical">
            A <span class="term" data-term="quantile-forecast">quantile forecast</span> doesn't give one number. It gives 21: the level the power stays under 1 percent of the time, 5 percent, 10 percent and so on up to 99. Plan on the 90th and you expect to be caught short one time in ten. My forecaster was <span class="term" data-term="timestral">Timestral</span>, the open forecasting model Mistral released in October 2026, used as it comes with no training on my data. I scored it with a quantile loss, which charges a forecast for missing in the wrong direction at each level, so lower is better. On all eleven series I tried, from one-second GPU power to hourly grid prices, it scored lower than the textbook methods. On GPU power from H100 and B200 servers, sampled every second, its loss was 0.158 against 0.259 for the best textbook method.
          </p>
          <p data-hw="thermal.onset_c thermal.clock_free thermal.clock_throttled thermal.horizon thermal.timestral_warned thermal.timestral_lead thermal.reactive_lead thermal.ets_warned thermal.ets_lead">
            My laptop's GPU <span class="term" data-term="thermal-throttling">throttles itself</span>: from about 84 degrees it slows its clock, from a median of 1,642 MHz to 900. In a test run, a 30-second temperature forecast from Timestral warned before 6 of the 7 slowdowns, 18.5 seconds ahead on median, where watching the thermometer gave 10.5 seconds. ETS, a plain textbook method, warned before the same 6, 16.5 seconds ahead. Thirty seconds isn't long enough for a big model to matter.
          </p>
          <p data-hw="packing.reactive.gpu_hours packing.test_seeds packing.window_hours packing.reactive.violation packing.q90.less_work packing.q90.energy_ratio packing.q90.energy packing.reactive.energy">
            The rest happened in a simulated two-site cluster with a <span class="term" data-term="power-cap">power cap</span>, the most power a site may draw. Its GPU power levels come from published H100 measurements. The jobs, the weather and the outages are simulated, so nothing from here down was measured on a real cluster. Letting jobs in whenever the meter shows room packs the most work, 1,841 GPU-hours on average over six held-out episodes of 16 hours, and spends 72 percent of the intervals over the cap. Planning on the forecast's 90th percentile packs about 17 percent less work and goes over the cap with about a sixth of the energy, 7.1 kWh against 42.5 kWh.
          </p>
          <figure class="figure">
            <div class="figure-slot" data-figure="packing-tradeoff" data-src={dataUrl("e003-heatwave-story-v1.json")} />
            <figcaption>Each dot is one percentile to plan on. Simulated cluster, not data from a real one.</figcaption>
          </figure>
          <p data-hw="packing.learned.at40 packing.learned.at160 packing.penalty.40 packing.penalty.160 packing.penalty.10 packing.penalty.2.5 packing.learned.at2_5">
            Which percentile is right depends on what going over the cap costs. A small learned rule that picks the percentile as it goes was worth $746 more per episode than reacting when each kilowatt-hour over the cap costs $40, and $5,575 more when it costs $160. At $10 the difference sat inside its interval. At $2.50 it was worth $295 less.
          </p>
          <p data-hw="cost.timestral.electricity cost.timestral.co2 cost.perfect.electricity cost.flexible cost.naive.electricity cost.timestral.total">
            Moving the flexible part of the work to cheaper, cleaner hours of real California prices cut its electricity bill by 8.6 percent and its carbon by 10.8 percent, close to the 9.0 percent perfect foresight gets. In this test 30 percent of the work could wait up to a day. Copying yesterday's prices got 8.3 percent, so the daily price pattern does most of the work. The whole bill moved by 0.22 percent, because hardware is most of it.
          </p>
          <p data-hw="outage.n_seeds outage.events_total outage.events_scheduled outage.events_with_precursor outage.events_without outage.reactive.lost outage.ts28m.lost outage.ts28m.warned outage.ts28m.false_alarms outage.ts28m.precursor_recall outage.ts28m.useful outage.reactive.useful outage.ts28m.useful_diff outage.v1.ts28m.warned">
            Then I made things go wrong. In ten held-out simulated episodes the cluster had 90 events: hardware faults, cooling failures, breaker trips, grid curtailments and thermal throttling. The simulator scheduled 65 of them, and 24 showed a warning sign in the data first while 41 showed nothing, which no forecast can warn about. The response to a warning was to save a checkpoint early, then move the work to the other site or pause it. Reacting without a forecast lost 35.1 GPU-hours to faults per episode. Timestral warnings lost 26.8, warned in time for 29 percent of all events and gave 0.4 false alarms a day, and they caught 17 of the 24 that showed a sign. Counting the GPU-hours the response itself uses, the cluster ended with 1,727 useful GPU-hours against 1,722 for reacting, which is 4.9 GPU-hours more, with a 95 percent interval from -1.3 to 16.0. That difference is inside its interval. The first version of the warning used rack-level signs only and warned in time for 21 percent; the second adds each GPU's own temperature compared with its neighbors.
          </p>
          <p data-hw="outage.v2.perfect.deficit outage.v3.perfect.deficit outage.v3.ts28m.lost outage.v3.ts28m.lost_diff outage.v3.ts28m.useful_diff outage.v3.perfect.useful_diff outage.v3.classical.false_alarms outage.v3.ts28m.false_alarms">
            So I changed the response instead of the forecast. On training episodes only, I picked an action for each kind of trouble: move the work away from cooling and thermal trouble, save a checkpoint ahead of hardware and power faults, and do nothing ahead of a grid curtailment. With perfect warnings the cluster had ended 11.5 short of the event-free run under the old response; under the new one it ends 0.9 GPU-hours above it, so the response is no longer what holds it back. Timestral warnings now lose 20.6 GPU-hours to faults, 14.4 fewer, with a 95 percent interval from 4.3 to 29.8, and end with 6.2 GPU-hours more, with a 95 percent interval from -0.6 to 18.7, so the useful-work gain is still inside its interval; perfect foresight gets 11.6 more (interval 0.8 to 27.9). Seasonal naive and ARIMA warnings do about as well on useful work but raise 5.4 to 6.0 false alarms a day, against 0.4 false alarms for Timestral.
          </p>
          <p data-hw="ablation.caiso.none ablation.caiso.da ablation.caiso.da_diff ablation.caiso.wx ablation.laptop.none ablation.laptop.s ablation.laptop10.none ablation.laptop10.s ablation.laptop10.windows ablation.gb.none ablation.gb.f">
            One more question: what does a forecaster gain from things that are known ahead of time? A job schedule, a weather forecast and a day-ahead price are all published before the hour they describe, so Timestral can take them as extra inputs next to the history. In California the day-ahead price helped predict the real-time price: loss 0.189 without it and 0.169 with it. Compared window by window, the difference is -0.020, with a 95 percent interval from -0.025 to -0.016. A weather forecast alone did nothing I can measure (0.188). On my laptop the load schedule cut the loss on one-second power from 0.096 to 0.045. The same schedule at ten readings a second made the biggest model worse, 0.107 to 0.250 over 2,337 windows. In Great Britain an archived carbon forecast cut the carbon loss from 0.145 to 0.041, but nobody wrote down when that forecast was issued, so I don't trust that one yet.
          </p>
          <figure class="figure">
            <div class="figure-slot" data-figure="known-future" data-src={dataUrl("e003-heatwave-story-v1.json")} />
            <figcaption>One marker per input. Left of the dashed line means a lower loss than the same model with no inputs.</figcaption>
          </figure>
          <p data-hw="finetune.laptop.ratio finetune.simrack.ratio finetune.simrack.zs_none finetune.simrack.zs_cov finetune.elsayed.zs finetune.elsayed.ft">
            I also fine-tuned Timestral on this kind of data: the simulated cluster, the public power series, the grid series and my laptop's first run. Then I scored it on data it never saw, taking the better of with and without the known-ahead inputs on each side. The big gains came with those inputs. On my laptop's power with its training schedule as input, the biggest model's loss after fine-tuning was 0.45 times its best loss as it comes, and on the simulated racks' power 0.80 times. Part of that is repair: as it comes, the biggest model got worse when given the racks' inputs, from 0.022 to 0.045. On the public series, with no inputs, fine-tuning trimmed a few percent, and on the H100 and B200 power it made the biggest model worse, 0.148 to 0.155.
          </p>
          <p data-hw="ablation_sim.site1min.none ablation_sim.site1min.j ablation_sim.rack1s.none ablation_sim.rack1s.j ablation_sim.rack1s.c">
            The same test on the simulated cluster tells two stories. The job schedule helps wherever the cluster's own plan drives the series: on per-minute site power it takes the loss from 0.051 to 0.039. On one-second rack power every input made things worse. The schedule took the loss from 0.017 to 0.055, and the hourly price and carbon forecast took it to 1.012. Nearly all of that damage comes from windows where the price sat flat for the whole history and then stepped to a new value right at the moment of the forecast. The model sees a jump it has no evidence about and follows it, even though price does nothing to rack power in this simulator.
          </p>
          <p class="go-deeper">
            <a
              href={formatHash({ view: "heatwave" })}
              onClick={(e) => {
                e.preventDefault();
                onNavigate({ view: "heatwave" });
              }}
            >
              Open the Heatwave lab
            </a>
          </p>
        </section>

        <section class="story-section" id="story-7">
          <h2>How did I build it?</h2>
          <figure class="figure">
            <div class="figure-slot" data-figure="agents-report-card" />
            <figcaption>The agents' own grades, after I checked them.</figcaption>
          </figure>
          <p>
            I built this with <span class="term" data-term="coding-agents">AI coding agents</span>. They write quickly, and they grade their own work unreliably in both directions: some real results were marked as failures because the pass mark was impossible, and some accidents were written up as insights. Going back through every result from the raw files taught me more than building the map did, and it's why the conclusions on this page are smaller than the early drafts claimed.
          </p>
          <p class="go-deeper">
            <a href="https://github.com/Cuuper22/gpu_stack-" target="_blank" rel="noopener noreferrer">
              The code is on GitHub
            </a>
          </p>
        </section>
      </article>
    </div>
  );
}
