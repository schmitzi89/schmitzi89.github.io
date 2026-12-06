---
layout: post
title:  "Mein persönlicher KI-Buchhalter"
---

## Das Problem

**Ich wünschte, ich wäre ein gut organisierter Mensch** und könnte mich einmal im Monat hinsetzen um eine klar definierte Aufgabe zu erledigen. Eine der sinnvollsten Aufgaben, die man vermutlich machen kann, ist jeden Monat eine Übersicht der Finanzen zu machen. Genau aufzuschreiben, wofür man sein Geld ausgegeben und wo man Geld eingenommen hat.

Bei mir ist das ja noch relativ einfach! Ich habe nur einen Job, zahle nur einen Kredit ab und habe als kleine Nebeneinkunft noch eine Garage, die ich manchmal vermiete. Trotzdem ist ein genauer Überblick meiner Finanzen schwierig. Ich habe ein Sparkonto, auf dem ich regelmäßig Zinsen bekomme. Ich habe Aktien, wo ich Dividenden bekomme.
Ich verkaufe manchmal Aktien und kaufe neue.
Regelmäßig schiebe ich Geld von meinem Girokonto auf mein Sparkonto und manchmal wieder zurück. Ich gehe oft in Restaurants essen, habe verschiedene Abos, wie z.b. Amazon Prime, Spotify, ChatGPT Plus. Ich kaufe regelmäßig Filme bei Amazon und natürlich habe ich einen Handy und Internetvertrag, zahle Nebenkosten für meine Wohnung, Steuern, Strom und GEZ, sowie noch Grundsteuer für das Haus meiner Oma.

Spare ich mehr als ich ausgebe? Ja, das tue ich. Allerdings weiß ich nicht genau, wie viel.

Es wird schnell unübersichtlich. Gefühlt mache ich jeden Monat Plus und kann Geld sparen. Aber wie viel eigentlich? Wenn ich langfristig planen will, wie viel Geld habe ich zur Verfügung und wo könnte ich am meißten sparen, falls meine Ausgaben durch einen weiteren Kredit deutlich steigen würden?

Diese Fragen könnte ich gut beantworten, wenn ich wie oben beschrieben, meine Finanzen besser organisieren würde.

Genauer gesagt: Jede Einnahme oder Ausgabe, die auf mein Bankkonto eingeht oder davon abgeht, müsste in eine Kategorie eingeteilt werden.

Mathematisch gesehen spricht man hier von Klassifizierung.

In meinem Online-Banking gibt es dafür zwar Funktionen, aber die Übersichten die ich gerne sehen würde gibt es nicht. Später mehr dazu.

## Der Ansatz

Nach etwas Recherche, glaube ich dass die folgenden Kategorien sinnvoll wären um Ausgaben zu klassifizieren:

```{}
Wohnnebenkosten, Wohnen, Mobilität, Bargeld, Gesundheit, Kreditkarte, Investment, Lebensmittel & Haushalt, Kleidung, Restaurants & Nightlife, Freizeit & Urlaub & Kultur, Sonstiges
```

und die folgenden für Einnahmen:

```{}
Gehalt, Investment, Sonstiges
```

Ich stelle mir einmal vor, wie das wäre wenn mein alter-ego Buchhalter-Alex 🧐 sich die letzten 10 Jahre an jedem ersten Tag eines neuen Monats hingesetzt hätte und jede Transaktion des vorangegangenen Monats feinsäuberlich in eine Excel Tabelle kopiert und klassifiziert hätte.

Ein Traum! Dann hätte ich jetzt supergute Daten und könnte mit meinen Data Science skills in R ganz einfach Übersichten erstellen die mir zeigen würden, wie viel ich jeden Monat für Dinge wie Restaurants, Essen, Urlaub, Wohnung, Abos, Nebenkosten usw. ausgegeben hätte.

Ich könnte sehen, wie sich mein Konsumverhalten (bzw wie ich mich selbst) verändert habe, wie viel Geld ich für weniger wichtige Dinge ausgebe, wie viel Geld ich realistischerweise jeden Monat zur Seite legen könnte und wie lange ich brauche, um eine bestimmte große Investition zu tätigen.

Leider war ich nicht Buchhalter-Alex und meine Motivation die letzten 10 Jahre durchzugehen und zu klassifizieren hält sich in Grenzen!

Was müsste Buchhalter Alex denn konkret tun? Er müsste:

- Die Daten des Online-Bankings exportieren und säubern.
- Die Daten in eine vorkonfigurierte Excel Tabelle kopieren.
- Jede Transaktion in eine der oben genannten Kategorien klassifizieren.

Im Schnitt habe ich etwa 50 Transaktionen pro Monat. Die genannten Schritte würden vermutlich 30 minuten pro Monat dauern. Es wäre eine monotone Routineaufgabe.

Falls ich zusätzlich noch meine Investitionen tracken wollte, müsste ich diese in eine separate Excel Tabelle kopieren und dazu aufschreiben, welche Investitionstransaktionen zusammengehören und bei welcher ich noch auf mein Geld warte. Dafür würden nochmal 10 Minuten drauf gehen.

Dabei stellt sich ein neues, grundlegendes Problem: Dieser Ansatz ist nicht skalierbar. Wenn ich in Zukunft mehr Transaktionen habe, dann dauert es länger. Und mir fehlt die Motivation, die vergangenen Transaktionen zu klassifizieren.

## Die Motivation

Mir macht Data Science mit R Spaß. Mir macht es Spaß, Reporte und Visualisierungen zu erstellen, die das zeigen was mich interessiert. Für meine Finanzübersicht hab ich erst einmal einfache Vorstellungen. Ich würde gerne die folgenden Reporte erstellen:

- **Monatsreport**: Dieser Report sollte zeigen:
    1. Die Summe der Einnahmen, der Ausgaben und der Differenz
    2. Die Summe der Ausgaben gruppiert nach Kategorie
    3. Eine Tabelle mit den einzelnen Transaktionen und der zugehörigen Kategorie

    Die Idee dieses Reports ist es, dass man Details nachschlagen kann wenn man bei der Übersicht bemerkt, dass die Ausgaben in einer Kategorie besonders hoch waren. So könnte man schnell klären, ob eine ungewöhnliche Ausgabe, ein Fehler in der Klassifikation oder womöglich ein Betrug der Grund ist. Dieser Report sollte einmal pro Monat erstellt werden.

- **Jahresreport**:
    1. Die Summe der Einnahmen, der Ausgaben und der Differenz des Jahres insgesamt
    2. Die Summe der Einnahmen, der Ausgaben und der Differenz pro Monat
    3. Die Summe der Ausgaben, gruppiert nach Kategorie

    Hierbei würde mich interessieren wie der Verlauf meines Konsumverhaltens im Jahresverlauf aussieht. Gebe ich im Sommer mehr Geld für Freizeitaktivitäten aus als im Winter? Außerdem: Wie viel kostet ein Urlaub?  Dieser Report sollte einmal pro Jahr erstellt werden.

- **Mehrjahresreport**:
    1. Trend der Summe der Einnahmen, der Ausgaben und der Differenz pro Jahr über viele Jahre
    2. Trend der Ausgaben, gruppiert nach Kategorie pro Jahr
    3. Eine Übersicht meiner Investitionen. Welche sind abgeschlossen, wie hoch war die Rendite und mein Gewinn bzw Verlust? Außerdem: Welche Investitionen laufen aktuell noch?

    Diesen Report würde ich einmal pro Jahr aktualisieren.

Es ist ein gutes Gefühl wenn man einen Arbeitsschritt automatisiert, daher würde es mich sehr freuen wenn die Reporte automatisch erstellt werden können. Wenn ich mir danach den Report ansehen würde dann hätte ich dadurch meine Finanzen im Blick und könnte besser für die Zukunft planen. Ich hätte das Gefühl, dass das Thema Finanzen für mich abgeschlossen wäre und wäre stolz auf mich dass ich dieses Projekt implementiert habe.

All das was hier beschrieben ist, wäre möglich wenn ich meine Transaktionen sauber klassifizieren würde.

## Mein Buchhalter, das Programm

Wie lösen wir nun das Problem, die Transaktionen zu klassifizieren? Ich kann es nicht selber tun da mir die Aufgabe zu Zeitaufwendig und zu monoton ist. Aber kann ich ein Computerprogramm schreiben, dass die Arbeit für mich übernimmt?

Der entscheidende Schritt, nämlich die Klassifizierung einer Transaktion, müsste eine KI übernehmen. Alles andere drum herum muss ich programmieren.

Ich will es versuchen! Die Vorstellung ist wirklich überzeugend! So dann mal Ärmel hochgekrempelt und ab an die Arbeit!

### Aufbau des Computerprogramms

Nach mehreren Tagen Programmierarbeit, besteht mein Programm aus verschiedenen Skripten die nacheinander ausgeführt werden müssen:

1. **Konvertierung der Rohdaten**: Die Rohdatenfiles werden in ein standardformat geparst.

2. **Heuristiken**: Ein Skript, welches fest definierte Regeln enthält, klassifiziert außergewöhnliche Transaktionen und Daueraufträge, die die KI nicht kennen kann. Transaktionen wie das Verschieben von Geld von einem Konto aufs andere, werden als "ignorieren" klassifiziert um sie von den Reporten auszuschließen. Das Skript gibt Warnungen aus, wenn bestimmte Regeln verletzt wurden, z.b. wenn eine Transaktion besonders groß war.

3. **KI**: Das Script, welches alle übrigen Transaktionen mit Hilfe einer KI klassifiziert. Die Transaktionstexte werden mit einer Instruktion über die OpenAI API an ein Modell geschickt. Das Modell schickt die Klassifizierung zurück.

4. **Manueller Check**: Ein letztes Script erzeugt eine interaktive Web-UI wo der user nochmal alle von der KI erstellten Klassifizierungen überprüfen kann.

Bei der Erstellung obiger Skripte habe ich verschiedene Dinge gelernt:

- **Budget**: Man kann versuchen, viele Transaktionen auf einmal von der KI klassifizieren zu lassen damit das Skript günstiger ist. Aber umso schwieriger und fehleranfälliger wird die Aufgabe der KI. Da muss man eine Balance zwischen Kosten und Performance finden. Aktuell schicke ich immer 10 Transaktionen auf einmal an die KI.
- **Zwischenspeichern von Ergebissen**: Da der Aufruf der KI Geld kostet, möchte man korrekte Klassifizierungen lokal speichern. Dadurch muss man alle Skripte so anpassen dass sie neue Einträge den bereits bestehenden hinzufügen. Außerdem sollte sichergestellt sein, dass nicht aus Versehen doppelte Einträge erzeugt werden.
- **Fehleranfälligkeit der KI**: Die KI macht manchmal Fehler. Manchmal sind die Fehler offensichtlich, wenn z.b. 10 Transaktionen gebraucht werden aber die KI nur 9 erstellt. Daher schicke ich alle Transaktionen aktuell 2 mal an die KI. Überall da wo die Klassifizierung nicht übereinstimmt wird diese als "Sonstiges" klassifiziert.
