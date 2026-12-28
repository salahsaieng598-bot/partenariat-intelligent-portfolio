import { BookOpen, Compass, MessageSquare } from 'lucide-react'

import {
  DefinitionList,
  EmptyState,
  PageHeader,
  SectionCard,
  StatusBadge,
} from '@/components/shared'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { AdvisoryWorkspaceState } from '@/types/api'

export function AdvisoryPage(props: {
  state: AdvisoryWorkspaceState
  onOpenChat: () => void
}) {
  const latestResponse = props.state.latestResponse
  const messageCount = props.state.history.length

  return (
    <div className="space-y-5">
      <PageHeader
        aside={<StatusBadge tone="success">Lecture seule</StatusBadge>}
        description="Conseil juridique et business pour cadrer vos partenariats. L'assistant eclaire, recommande et oriente — il ne publie, ne matche et ne genere aucun document."
        eyebrow="Assistant Conseil"
        title="Workspace de guidance strategique"
      />

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1.55fr)_minmax(330px,0.85fr)]">
        <SectionCard
          title="Conversation conseil"
          subtitle="La conversation s'ouvre dans le panneau lateral partage, en mode conseil."
        >
          <div className="flex flex-col items-start gap-4">
            <div className="bg-success/12 text-success flex size-11 items-center justify-center rounded-xl">
              <Compass className="size-6" />
            </div>
            <p className="text-muted-foreground max-w-prose text-sm leading-relaxed">
              Posez vos questions juridiques, contractuelles ou metier. Le canal
              conseil reste en lecture seule : aucune offre n'est creee ou modifiee
              depuis ici.
            </p>
            <Button onClick={props.onOpenChat}>
              <MessageSquare className="size-4" />
              {messageCount > 0 ? 'Reprendre la conversation' : 'Ouvrir la conversation'}
            </Button>
            {messageCount > 0 ? (
              <p className="text-muted-foreground text-xs">
                {messageCount} message(s) dans le fil conseil.
              </p>
            ) : null}
          </div>
        </SectionCard>

        <aside className="flex flex-col gap-4">
          <SectionCard
            tone="accent"
            title="Garantie produit"
            subtitle="Cet assistant reste physiquement incapable de publier, matcher ou generer des documents."
          >
            <DefinitionList
              items={[
                {
                  label: 'Outils autorises',
                  value: 'Retrieval advisory uniquement',
                },
                { label: "Etat de l'offre", value: 'Aucune mutation' },
                {
                  label: 'Action suivante',
                  value:
                    latestResponse?.recommended_next_step ??
                    'Bascule vers Assistant Offre quand le besoin est mur.',
                },
              ]}
            />
          </SectionCard>

          <SectionCard
            title="Sources et confiance"
            subtitle="Le contenu retrouve reste visible et distinct de la reponse."
          >
            {latestResponse?.sources?.length ? (
              <div className="space-y-3">
                {latestResponse.sources.map((source, index) => (
                  <article
                    key={`${source.source}-${source.title}-${index}`}
                    className="border-border bg-background/40 rounded-lg border p-4"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <strong className="text-sm font-semibold">
                        {source.title}
                      </strong>
                      <Badge variant="muted">{source.topic}</Badge>
                    </div>
                    <p className="text-muted-foreground mt-2 text-sm leading-relaxed">
                      {source.excerpt}
                    </p>
                    <p className="text-muted-foreground mt-2 font-mono text-xs">
                      {source.source}
                    </p>
                  </article>
                ))}
              </div>
            ) : (
              <EmptyState
                icon={<BookOpen className="size-6" />}
                title="Sources advisory en attente"
                body="Les passages recuperes apparaitront ici apres votre premiere question."
              />
            )}
          </SectionCard>
        </aside>
      </div>
    </div>
  )
}
