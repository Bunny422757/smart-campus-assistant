import type { ReactNode } from "react";
import { ArrowUpRight, BookOpen, GraduationCap, MapPin, ShieldCheck } from "lucide-react";
import campusPhoto from "@/assets/griet-campus.webp";

const IS_DEMO = import.meta.env.VITE_SYNTHETIC_DEMO === "1";
const IS_CAMPUS_PAGES = import.meta.env.MODE === "pages-campus";
const QUESTIONS = IS_DEMO ? [
  { icon: BookOpen, theme: "syllabus", title: "Example course", query: "What topics are in Unit I of Fictional Data Systems?" },
  { icon: ShieldCheck, theme: "policy", title: "Example attendance policy", query: "What minimum attendance does the fictional policy require?" },
  { icon: GraduationCap, theme: "placement", title: "Example placement totals", query: "How many students were placed in 2042-43?" },
] : IS_CAMPUS_PAGES ? [
  { icon: BookOpen, theme: "syllabus", title: "GR22 CSE courses", query: "What courses are in GR22 CSE semester 3?" },
  { icon: GraduationCap, theme: "placement", title: "Semester credit comparison", query: "Compare GR22 CSE and ECE semester 3 credits." },
  { icon: ShieldCheck, theme: "policy", title: "Engineering labs", query: "Show the GR22 AIML 2-1 labs." },
] : [
  { icon: BookOpen, theme: "syllabus", title: "GR22 CSE courses", query: "What courses are in GR22 CSE semester 3?" },
  { icon: ShieldCheck, theme: "policy", title: "Exam attendance", query: "What minimum attendance do GR22 EEE students need?" },
  { icon: GraduationCap, theme: "placement", title: "Placement outcomes", query: "How many students were placed in 2015-16?" },
];

export default function WelcomeHero({ composer, onSuggestionClick, disabled }: {
  composer: ReactNode;
  onSuggestionClick: (query: string) => void;
  disabled: boolean;
}) {
  return (
    <div className="campus-home mx-auto w-full max-w-[76rem] px-4 pb-10 pt-5 sm:px-8 lg:px-11 lg:pt-9">
      <section className="campus-welcome relative isolate grid overflow-hidden rounded-[1.65rem] lg:grid-cols-[0.88fr_1.12fr]">
        <div className="campus-welcome-copy relative px-6 pb-8 pt-8 sm:px-9 sm:pt-10 lg:px-10 lg:pb-15 lg:pt-12">
          <p className="campus-eyebrow flex items-center gap-2 text-xs font-semibold uppercase">
            <span aria-hidden="true" /> {IS_DEMO ? "Synthetic demonstration"
              : IS_CAMPUS_PAGES ? "Independent student-support initiative" : "GRIET student resources"}
          </p>
          <h1 className="campus-display mt-4 text-[clamp(2.5rem,5vw,4.4rem)] leading-[0.99] text-white">
            Ask your<br className="hidden lg:block" /> campus.
          </h1>
          <p className="mt-4 max-w-[23rem] text-sm leading-relaxed text-[#fae8df] sm:text-base">
            {IS_DEMO ? "Explore fictional syllabus, policy, and placement examples." : IS_CAMPUS_PAGES
              ? "Find GR22 courses, labs, and credits with page links to the official handbooks."
              : "Find your syllabus, check academic regulations, and explore historical placement records."}
          </p>
        </div>
        <figure className="campus-panorama relative min-h-32 overflow-hidden sm:min-h-42 lg:min-h-0">
          <img src={campusPhoto} alt="Main GRIET academic building viewed from across the campus" className="absolute inset-0 size-full object-cover" fetchPriority="high" />
          <figcaption className="absolute right-4 top-4 flex items-center gap-1.5 rounded-full bg-[#271b16]/85 px-3 py-1.5 text-xs font-medium text-white lg:bottom-10 lg:right-5 lg:top-auto">
            <MapPin className="size-3.5" aria-hidden="true" /> Bachupally campus
          </figcaption>
        </figure>
      </section>

      <section aria-labelledby="campus-ask-title" className="campus-home-composer relative z-10 mx-auto -mt-4 rounded-2xl border border-border bg-card p-3 sm:-mt-6 sm:w-[calc(100%-3.5rem)] sm:p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 px-1.5">
          <h2 id="campus-ask-title" className="text-sm font-semibold text-foreground">Ask a question</h2>
          <p className="flex items-center gap-1.5 text-xs text-foreground-muted">
            <ShieldCheck className="size-3.5 text-primary" aria-hidden="true" /> {IS_DEMO ? "Answers cite fictional documents" : "Answers cite campus documents"}
          </p>
        </div>
        {composer}
      </section>

      <section aria-labelledby="suggestions-title" className="mt-6 sm:mt-8">
        <h2 id="suggestions-title" className="mb-3 text-base font-semibold tracking-tight text-foreground">Suggested questions</h2>
        <div className="grid gap-3 sm:grid-cols-3 sm:gap-4">
          {QUESTIONS.map(({ icon: Icon, theme, title, query }) => (
            <button type="button" key={title} onClick={() => onSuggestionClick(query)} disabled={disabled}
              className="campus-suggestion group relative flex min-h-[5rem] items-start gap-3 rounded-2xl border border-border bg-card p-3.5 text-left disabled:opacity-60 sm:min-h-33 sm:flex-col sm:gap-3 sm:p-4">
              <span className={`campus-topic-icon campus-topic-icon--${theme} flex size-9 shrink-0 items-center justify-center rounded-lg`}>
                <Icon className="size-[1.125rem]" />
              </span>
              <span className="min-w-0">
                <span className="block pr-5 text-sm font-semibold text-foreground sm:pr-1">{title}</span>
                <span className="mt-1 block pr-5 text-xs leading-5 text-foreground-muted sm:pr-0">{query}</span>
              </span>
              <ArrowUpRight className="absolute right-3.5 top-3.5 size-4 text-foreground-muted transition group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-primary" />
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
