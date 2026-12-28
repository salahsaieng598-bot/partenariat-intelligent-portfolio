import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Building2, Search } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  EmptyState,
  InitialsAvatar,
  PageHeader,
  SectionCard,
  StatusBadge,
} from '@/components/shared'
import { FastApiClient } from '@/lib/api'
import type { DirectoryResult, EnterpriseDirectoryItem } from '@/types/api'

function completenessTone(score: number): 'success' | 'warning' | 'neutral' {
  if (score >= 80) return 'success'
  if (score >= 50) return 'warning'
  return 'neutral'
}

export function DirectoryPage(props: { authToken: string | null }) {
  const client = useMemo(() => new FastApiClient(), [])
  const [query, setQuery] = useState('')
  const [sector, setSector] = useState('')
  const [zone, setZone] = useState('')
  const [result, setResult] = useState<DirectoryResult | null>(null)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const runSearch = useCallback(async () => {
    if (!props.authToken) return
    setPending(true)
    setError(null)
    try {
      const response = await client.searchDirectory(
        { q: query.trim() || undefined, sector: sector.trim() || undefined, zone: zone.trim() || undefined, limit: 30 },
        props.authToken,
      )
      setResult(response)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Recherche impossible.')
    } finally {
      setPending(false)
    }
  }, [client, props.authToken, query, sector, zone])

  useEffect(() => {
    void runSearch()
    // Initial load only; subsequent searches are explicit.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [props.authToken])

  const items: EnterpriseDirectoryItem[] = result?.items ?? []

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Annuaire"
        title="Repertoire des entreprises"
        description="Recherchez et inspectez les entreprises de la plateforme : profils, secteurs, zones et types de partenariat. Trouver et comprendre des entreprises, pas seulement creer des offres."
        aside={<StatusBadge tone="accent">{result?.total ?? 0} entreprise(s)</StatusBadge>}
      />

      <SectionCard title="Rechercher" subtitle="Filtrez par nom, secteur ou zone geographique.">
        <form
          className="grid gap-3 md:grid-cols-[1.4fr_1fr_1fr_auto] md:items-end"
          onSubmit={(event) => {
            event.preventDefault()
            void runSearch()
          }}
        >
          <div className="space-y-1.5">
            <Label htmlFor="dir-q">Nom</Label>
            <Input id="dir-q" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Nom d'entreprise" />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="dir-sector">Secteur</Label>
            <Input id="dir-sector" value={sector} onChange={(e) => setSector(e.target.value)} placeholder="agroalimentaire" />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="dir-zone">Zone</Label>
            <Input id="dir-zone" value={zone} onChange={(e) => setZone(e.target.value)} placeholder="Casablanca" />
          </div>
          <Button type="submit" disabled={pending}>
            <Search className="size-4" />
            Rechercher
          </Button>
        </form>
        {error ? <p className="text-destructive mt-3 text-sm">{error}</p> : null}
      </SectionCard>

      <SectionCard title="Resultats" subtitle="Cliquez une entreprise pour ouvrir son profil.">
        {pending ? (
          <p className="text-muted-foreground text-sm">Chargement...</p>
        ) : items.length === 0 ? (
          <EmptyState
            icon={<Building2 className="size-6" />}
            title="Aucune entreprise trouvee"
            body="Ajustez vos filtres ou revenez quand davantage d'entreprises auront rejoint la plateforme."
          />
        ) : (
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {items.map((item) => (
              <Link
                key={item.enterprise_id}
                to={`/entreprise/${encodeURIComponent(item.enterprise_id)}`}
                className="border-border bg-card hover:border-primary/40 hover:bg-accent/30 flex h-full flex-col rounded-xl border p-5 transition-colors"
              >
                <div className="flex items-start gap-3">
                  <InitialsAvatar name={item.display_name} size="sm" />
                  <div className="min-w-0 flex-1">
                    <p className="line-clamp-1 text-sm font-semibold">
                      {item.display_name || 'Entreprise'}
                    </p>
                    <p className="text-muted-foreground mt-0.5 line-clamp-1 text-xs">
                      {item.sector || 'Secteur non precise'}
                    </p>
                  </div>
                  <StatusBadge tone={completenessTone(item.completeness_score)}>
                    {item.completeness_score}%
                  </StatusBadge>
                </div>
                <div className="mt-4 flex flex-wrap gap-1.5">
                  {item.region ? <Badge variant="outline">{item.region}</Badge> : null}
                  {item.country ? <Badge variant="outline">{item.country}</Badge> : null}
                  {item.legal_form ? <Badge variant="muted">{item.legal_form}</Badge> : null}
                </div>
                {item.partnership_types.length ? (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {item.partnership_types.slice(0, 3).map((type) => (
                      <Badge key={type} variant="secondary">
                        {type}
                      </Badge>
                    ))}
                  </div>
                ) : null}
              </Link>
            ))}
          </div>
        )}
      </SectionCard>
    </div>
  )
}
