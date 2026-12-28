import { Link } from 'react-router-dom'
import {
  ArrowRight,
  Bot,
  Building2,
  Check,
  FileCheck2,
  FileText,
  Layers3,
  LockKeyhole,
  Network,
  Play,
  SearchCheck,
  Send,
  ShieldCheck,
  Sparkles,
  Store,
  Target,
  Workflow,
} from 'lucide-react'

import { ModeToggle } from '@/components/theme/mode-toggle'
import { Button } from '@/components/ui/button'

const demoVideoUrl = import.meta.env.VITE_PRODUCT_DEMO_VIDEO_URL?.trim()
const demoPosterUrl = import.meta.env.VITE_PRODUCT_DEMO_POSTER_URL?.trim()

export function LandingPage(props: {
  isAuthenticated: boolean
  accountName: string | null
}) {
  const workspaceTarget = props.isAuthenticated ? '/tableau-de-bord' : '/connexion'

  return (
    <div className="bg-background min-h-dvh overflow-x-hidden">
      <header className="bg-background/80 sticky top-0 z-40 border-b backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-[88rem] items-center justify-between px-5 sm:px-6 lg:px-8">
          <Link to="/" className="flex items-center gap-3" aria-label="Accueil Partenariat Intelligent">
            <span className="bg-primary text-primary-foreground flex size-9 items-center justify-center rounded-lg text-sm font-bold shadow-sm">
              PI
            </span>
            <span className="leading-tight">
              <span className="block text-sm font-semibold">Partenariat Intelligent</span>
              <span className="text-muted-foreground block text-xs">Plateforme B2B augmentée par l'IA</span>
            </span>
          </Link>

          <nav className="text-muted-foreground hidden items-center gap-6 text-sm md:flex" aria-label="Navigation publique">
            <a className="hover:text-foreground transition-colors" href="#plateforme">
              Plateforme
            </a>
            <a className="hover:text-foreground transition-colors" href="#demonstration">
              Démonstration
            </a>
            <a className="hover:text-foreground transition-colors" href="#fonctionnement">
              Fonctionnement
            </a>
          </nav>

          <div className="flex items-center gap-2">
            <ModeToggle />
            <Button asChild size="sm">
              <Link to={workspaceTarget}>
                {props.isAuthenticated ? 'Mon espace' : 'Se connecter'}
                <ArrowRight className="size-4" />
              </Link>
            </Button>
          </div>
        </div>
      </header>

      <main>
        <section className="relative isolate border-b">
          <div className="surface-grid pointer-events-none absolute inset-0 -z-20 opacity-70" />
          <div className="bg-primary/15 pointer-events-none absolute -top-32 left-[60%] -z-10 size-[34rem] rounded-full blur-[130px]" />
          <div className="mx-auto grid max-w-[88rem] items-center gap-14 px-5 py-20 sm:px-6 lg:grid-cols-[1.05fr_0.95fr] lg:px-8 lg:py-28">
            <div className="max-w-3xl">
              <div className="border-primary/20 bg-primary/5 text-primary mb-6 inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold tracking-wide uppercase">
                <Sparkles className="size-3.5" />
                Intelligence partenariale B2B
              </div>
              <h1 className="max-w-4xl text-4xl leading-[1.04] font-semibold tracking-[-0.045em] sm:text-5xl lg:text-7xl">
                Du besoin métier au partenaire,
                <span className="text-primary block">avec une décision traçable.</span>
              </h1>
              <p className="text-muted-foreground mt-7 max-w-2xl text-base leading-7 sm:text-lg">
                Structurez vos offres, identifiez des partenaires compatibles,
                générez les documents utiles et suivez les candidatures depuis un
                seul espace sécurisé.
              </p>

              <div className="mt-9 flex flex-col gap-3 sm:flex-row">
                <Button asChild size="lg">
                  <Link to={workspaceTarget}>
                    {props.isAuthenticated
                      ? `Ouvrir l'espace ${props.accountName ?? 'entreprise'}`
                      : 'Accéder à la plateforme'}
                    <ArrowRight className="size-4" />
                  </Link>
                </Button>
                <Button asChild size="lg" variant="outline">
                  <a href="#demonstration">
                    <Play className="size-4" />
                    Voir la démonstration
                  </a>
                </Button>
              </div>

              <div className="text-muted-foreground mt-8 flex flex-wrap gap-x-6 gap-y-3 text-sm">
                <span className="flex items-center gap-2">
                  <Check className="text-success size-4" /> Matching hybride
                </span>
                <span className="flex items-center gap-2">
                  <Check className="text-success size-4" /> Assistants spécialisés
                </span>
                <span className="flex items-center gap-2">
                  <Check className="text-success size-4" /> Documents traçables
                </span>
              </div>
            </div>

            <DecisionPreview />
          </div>
        </section>

        <section id="plateforme" className="mx-auto max-w-[88rem] px-5 py-20 sm:px-6 lg:px-8 lg:py-24">
          <SectionIntro
            eyebrow="Un cycle de partenariat complet"
            title="Trois espaces métier, une même source de vérité"
            description="Chaque action reste rattachée à l'entreprise, à l'offre et à son historique : de la création jusqu'à la décision humaine."
          />

          <div className="mt-12 grid gap-5 lg:grid-cols-3">
            <ProductCard
              index="01"
              icon={Layers3}
              title="Piloter mes offres"
              description="L'assistant opérationnel transforme la conversation en offre structurée, puis déclenche matching, documents et publication."
              items={['Construction conversationnelle', 'Suivi du cycle de vie', 'Documents et candidatures liés']}
            />
            <ProductCard
              index="02"
              icon={Send}
              title="Suivre mes soumissions"
              description="Candidatez aux opportunités avec un dossier structuré et suivez chaque réponse sans perdre le contexte de l'offre."
              items={['Pièces demandées par le RFP', 'Complétude du dossier', 'Statuts et décisions suivis']}
            />
            <ProductCard
              index="03"
              icon={Store}
              title="Explorer le marché"
              description="Consultez les offres ouvertes, les profils d'entreprise et les opportunités pertinentes pour votre activité."
              items={['Annonces publiques', 'Annuaire entreprises', 'Opportunités recommandées']}
            />
          </div>
        </section>

        <section id="demonstration" className="border-y bg-card/40">
          <div className="mx-auto grid max-w-[88rem] gap-10 px-5 py-20 sm:px-6 lg:grid-cols-[0.72fr_1.28fr] lg:items-center lg:px-8 lg:py-24">
            <div>
              <div className="bg-primary/10 text-primary flex size-11 items-center justify-center rounded-xl">
                <Play className="size-5" />
              </div>
              <h2 className="mt-6 text-3xl font-semibold tracking-[-0.035em] sm:text-4xl">
                Comprendre la plateforme en quelques minutes
              </h2>
              <p className="text-muted-foreground mt-5 leading-7">
                La vidéo présentera un parcours complet : création d'une offre,
                matching explicable, génération d'un RFP, publication et suivi
                d'une candidature.
              </p>
              <div className="mt-7 space-y-3 text-sm">
                <VideoChapter number="01" label="Structurer le besoin avec l'Assistant Offre" />
                <VideoChapter number="02" label="Comparer les recommandations de partenaires" />
                <VideoChapter number="03" label="Publier et suivre les candidatures" />
              </div>
            </div>

            <div className="border-border bg-background relative aspect-video overflow-hidden rounded-2xl border shadow-2xl shadow-black/10">
              {demoVideoUrl ? (
                <video
                  className="size-full object-cover"
                  controls
                  playsInline
                  preload="metadata"
                  poster={demoPosterUrl || undefined}
                >
                  <source src={demoVideoUrl} />
                  Votre navigateur ne prend pas en charge la lecture vidéo.
                </video>
              ) : (
                <div className="surface-grid flex size-full items-center justify-center p-8">
                  <div className="bg-background/90 max-w-sm rounded-2xl border p-7 text-center shadow-xl backdrop-blur">
                    <span className="bg-primary text-primary-foreground mx-auto flex size-14 items-center justify-center rounded-full shadow-lg">
                      <Play className="ml-0.5 size-5 fill-current" />
                    </span>
                    <p className="mt-5 font-semibold">Vidéo de démonstration</p>
                    <p className="text-muted-foreground mt-2 text-sm leading-6">
                      L'emplacement est prêt. La vidéo finale sera ajoutée ici
                      sans modifier la mise en page.
                    </p>
                    <span className="bg-muted text-muted-foreground mt-4 inline-flex rounded-full px-3 py-1 text-xs font-medium">
                      Bientôt disponible
                    </span>
                  </div>
                </div>
              )}
            </div>
          </div>
        </section>

        <section id="fonctionnement" className="mx-auto max-w-[88rem] px-5 py-20 sm:px-6 lg:px-8 lg:py-24">
          <SectionIntro
            eyebrow="IA hybride, contrôle humain"
            title="Des composants spécialisés plutôt qu'une boîte noire"
            description="La plateforme combine compréhension du besoin, recherche hybride, règles métier et génération documentaire, tout en laissant la décision finale à l'utilisateur."
          />

          <div className="mt-12 grid gap-4 md:grid-cols-2 xl:grid-cols-4">
            <Capability icon={Bot} label="Assistants LLM" text="Conseil juridique et business séparé du pilotage opérationnel." />
            <Capability icon={SearchCheck} label="Matching explicable" text="Sémantique, BM25 et filtres métier réunis dans un classement lisible." />
            <Capability icon={Network} label="Signal relationnel" text="Une couche graphe expérimentale complète les signaux de recherche sans les remplacer." />
            <Capability icon={FileCheck2} label="RAG documentaire" text="RFP, NDA et autres artefacts produits depuis un contexte structuré et traçable." />
          </div>

          <div className="border-border bg-card mt-8 grid gap-8 rounded-2xl border p-7 lg:grid-cols-[0.8fr_1.2fr] lg:items-center lg:p-10">
            <div>
              <div className="bg-success/10 text-success flex size-11 items-center justify-center rounded-xl">
                <LockKeyhole className="size-5" />
              </div>
              <h3 className="mt-5 text-2xl font-semibold tracking-tight">Le conseil fait partie de l'espace privé</h3>
              <p className="text-muted-foreground mt-3 leading-7">
                Même lorsqu'il n'exécute aucune action, l'Assistant Conseil peut
                manipuler un contexte juridique ou commercial sensible. Son accès
                nécessite donc une authentification entreprise.
              </p>
            </div>
            <div className="grid gap-3 sm:grid-cols-3">
              <TrustItem icon={ShieldCheck} title="Contexte protégé" text="Les échanges restent liés au compte." />
              <TrustItem icon={Building2} title="Identité vérifiable" text="Chaque action porte l'entreprise connectée." />
              <TrustItem icon={FileText} title="Historique cohérent" text="Conseils et workflows restent séparés." />
            </div>
          </div>
        </section>

        <section className="border-t">
          <div className="mx-auto max-w-[88rem] px-5 py-16 sm:px-6 lg:px-8">
            <div className="bg-foreground text-background relative overflow-hidden rounded-3xl px-7 py-12 sm:px-12 lg:flex lg:items-center lg:justify-between lg:gap-12">
              <div className="bg-primary/40 absolute -top-24 right-12 size-64 rounded-full blur-[100px]" />
              <div className="relative max-w-2xl">
                <p className="text-background/65 text-xs font-semibold tracking-[0.18em] uppercase">Prêt à collaborer autrement ?</p>
                <h2 className="mt-4 text-3xl font-semibold tracking-[-0.035em] sm:text-4xl">
                  Transformez un besoin en opportunité partenariale structurée.
                </h2>
              </div>
              <Button asChild size="lg" className="relative mt-8 lg:mt-0">
                <Link to={workspaceTarget}>
                  {props.isAuthenticated ? 'Revenir au tableau de bord' : 'Créer mon espace entreprise'}
                  <ArrowRight className="size-4" />
                </Link>
              </Button>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t">
        <div className="text-muted-foreground mx-auto flex max-w-[88rem] flex-col gap-3 px-5 py-7 text-xs sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <p>Partenariat Intelligent · Plateforme d'aide à la décision B2B</p>
          <p>Décision finale humaine · Contexte entreprise sécurisé</p>
        </div>
      </footer>
    </div>
  )
}

function DecisionPreview() {
  return (
    <div className="border-border bg-card/90 relative rounded-3xl border p-4 shadow-2xl shadow-black/10 backdrop-blur sm:p-6">
      <div className="flex items-center justify-between border-b pb-4">
        <div>
          <p className="text-muted-foreground text-[0.68rem] font-semibold tracking-[0.16em] uppercase">Dossier partenaire</p>
          <p className="mt-1 font-semibold">Distribution logicielle · Casablanca</p>
        </div>
        <span className="bg-success/10 text-success rounded-full px-3 py-1 text-xs font-semibold">Prêt</span>
      </div>

      <div className="mt-5 space-y-3">
        <PreviewStep icon={Workflow} index="01" title="Offre structurée" text="Besoin, zone et exigences extraits" state="Terminé" />
        <PreviewStep icon={Target} index="02" title="Matching hybride" text="C1 sémantique · C2 lexical · C3 règles" state="10 candidats" accent />
        <PreviewStep icon={FileText} index="03" title="Dossier documentaire" text="RFP rattaché à l'offre" state="Disponible" />
      </div>

      <div className="bg-muted/60 mt-5 grid grid-cols-3 gap-2 rounded-2xl p-3">
        <MiniMetric value="50" label="C1" />
        <MiniMetric value="42" label="C2" />
        <MiniMetric value="4" label="Après C3" />
      </div>
    </div>
  )
}

function PreviewStep(props: {
  icon: typeof Workflow
  index: string
  title: string
  text: string
  state: string
  accent?: boolean
}) {
  const Icon = props.icon
  return (
    <div className={`flex items-center gap-3 rounded-2xl border p-3.5 ${props.accent ? 'border-primary/30 bg-primary/5' : 'bg-background/70'}`}>
      <span className={`flex size-10 shrink-0 items-center justify-center rounded-xl ${props.accent ? 'bg-primary text-primary-foreground' : 'bg-muted text-muted-foreground'}`}>
        <Icon className="size-4" />
      </span>
      <div className="min-w-0 flex-1">
        <p className="text-xs font-semibold"><span className="text-muted-foreground mr-2">{props.index}</span>{props.title}</p>
        <p className="text-muted-foreground mt-1 truncate text-xs">{props.text}</p>
      </div>
      <span className="text-muted-foreground text-[0.68rem] font-medium">{props.state}</span>
    </div>
  )
}

function MiniMetric(props: { value: string; label: string }) {
  return (
    <div className="bg-background rounded-xl border px-3 py-2 text-center">
      <p className="font-mono text-lg font-semibold">{props.value}</p>
      <p className="text-muted-foreground text-[0.62rem] font-semibold tracking-wide uppercase">{props.label}</p>
    </div>
  )
}

function SectionIntro(props: { eyebrow: string; title: string; description: string }) {
  return (
    <div className="max-w-3xl">
      <p className="text-primary text-xs font-semibold tracking-[0.18em] uppercase">{props.eyebrow}</p>
      <h2 className="mt-4 text-3xl font-semibold tracking-[-0.035em] sm:text-4xl">{props.title}</h2>
      <p className="text-muted-foreground mt-5 max-w-2xl leading-7">{props.description}</p>
    </div>
  )
}

function ProductCard(props: {
  index: string
  icon: typeof Layers3
  title: string
  description: string
  items: string[]
}) {
  const Icon = props.icon
  return (
    <article className="border-border bg-card group rounded-2xl border p-6 shadow-sm transition-transform duration-300 hover:-translate-y-1">
      <div className="flex items-center justify-between">
        <span className="bg-primary/10 text-primary flex size-11 items-center justify-center rounded-xl"><Icon className="size-5" /></span>
        <span className="text-muted-foreground font-mono text-xs">{props.index}</span>
      </div>
      <h3 className="mt-6 text-xl font-semibold">{props.title}</h3>
      <p className="text-muted-foreground mt-3 min-h-20 text-sm leading-6">{props.description}</p>
      <ul className="mt-6 space-y-3 border-t pt-5">
        {props.items.map((item) => (
          <li key={item} className="flex items-center gap-2 text-sm">
            <Check className="text-success size-4" /> {item}
          </li>
        ))}
      </ul>
    </article>
  )
}

function VideoChapter(props: { number: string; label: string }) {
  return (
    <div className="flex items-center gap-3">
      <span className="border-primary/20 bg-primary/5 text-primary flex size-8 items-center justify-center rounded-lg font-mono text-[0.68rem] font-semibold">{props.number}</span>
      <span>{props.label}</span>
    </div>
  )
}

function Capability(props: { icon: typeof Bot; label: string; text: string }) {
  const Icon = props.icon
  return (
    <article className="border-border bg-card rounded-2xl border p-5">
      <Icon className="text-primary size-5" />
      <h3 className="mt-5 font-semibold">{props.label}</h3>
      <p className="text-muted-foreground mt-2 text-sm leading-6">{props.text}</p>
    </article>
  )
}

function TrustItem(props: { icon: typeof ShieldCheck; title: string; text: string }) {
  const Icon = props.icon
  return (
    <div className="bg-background rounded-xl border p-4">
      <Icon className="text-primary size-4" />
      <p className="mt-4 text-sm font-semibold">{props.title}</p>
      <p className="text-muted-foreground mt-1 text-xs leading-5">{props.text}</p>
    </div>
  )
}
