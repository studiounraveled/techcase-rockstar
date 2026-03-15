## Introductie

Het leven van een IT Rockstar gaat natuurlijk niet over rozen. Zowel zakelijk als privé hebben wij dagelijks te maken met de meest uiteenlopende irritaties. Als Rockstar in hart en nieren doe je er natuurlijk alles aan om die ongemakken weg te automatiseren en als de wereld daar ook beter van wordt is dat uiteraard mooi meegenomen.

Daarom bieden we jou graag een technische challenge aan! De uitdaging is als volgt:

Zoals onze naam doet vermoeden hebben we een bijzondere link met muziek, en dan vooral keiharde rockmuziek. Dat genre is enorm uiteenlopend en heeft een prachtige historie. Van onze ML Rockstars wordt verwacht dat ze een dataset snel en kundig uit elkaar kunnen trekken en de juiste informatie inzichtelijk kunnen maken om voorspellingen over te doen. Aan jou dus om de data te vertalen naar een interessante Machine Learning use case.

We willen dat de data opgeschoond wordt en dat er exploratory data analysis (EDA) wordt gedaan. Daarnaast verwachten we dat een Machine Learning Engineer in staat moet zijn om een model te trainen en dat het model getest kan worden met nieuwe data via een API.

_Good luck and may the force be with you!_

## De opdracht

Rockstars houden van muziek en in het bijzonder rockmuziek. Maar hoe kunnen we data en machine learning inzetten om de populariteit, luistergedrag en voorkeuren van rockliefhebbers beter te begrijpen? Hiervoor zijn twee datasets beschikbaar gemaakt met Airplay statistieken over rockmuziek op de internationale radio en het luistergedrag van rockfans. Je krijgt de vrijheid om zelf een ML use case te bedenken aan de hand van deze datasets.

> TIP: Je kunt ervoor kiezen je oplossing te maken in de cloud. Bij de grote cloudproviders Azure, AWS en GCP kun je een gratis tegoed krijgen of gratis gebruik maken van een aantal diensten. Natuurlijk mag je jouw oplossing ook lokaal of in een Docker container maken!

### De datasets

Je hebt toegang tot twee datasets die te vinden zijn in de `data/` folder. De eerste `rock-songs-raw-data-ml.txt` bevat informatie van verschillende radiostations met de rocknummers die ze hebben uitgezonden.
De tweede dataset `user_data.txt` is een aparte dump die bestaat uit luisteraars en hun laatst beluisterde rocknummbers.

- `rock-songs-raw-data-ml.txt`:

  - `UNIQUE_ID`: een unieke ID die aan elke stream van een muzieknummer is toegewezen, gevormd door de `CALLSIGN` van het station dat het speelde en een viercijferig getal, waarbij `0001` het laatste nummer is dat op het station in onze set is gespeeld en het hoogste getal het eerste nummer is.
  - `RAW_SONG`: de titel die van het radiostation is gescraped.
  - `RAW_ARTIST`: de artiestennaam die van het radiostation is gescraped.
  - `CALLSIGN`: de unieke ID van het radiostation van waar het nummer gedraaid wordt.
  - `TIME`: HINT: dit element is in Python notatie ;)!
  - `SUBGENRE`: De subgenre(s) van het muzieknummer.
  - `RELEASE_YEAR`: Het jaar waarin het nummer is uitgebracht.
  - `LISTENER_COUNT`: Het aantal luisteraars dat naar het nummer luisterde via het radiostation.

- `user_data.txt`:
  - `USER_ID`: het unieke ID van de luisteraar.
  - `SEX`: geslacht van de luisteraar, `male` of `female`.
  - `AGE_CATEGORY`: leeftijdscategorie van de luisteraar, `18-24`, `25-34`, `35-44`, `45-54`, `55-64` of `65+`.
  - `RAW_ARTIST`: de artiestennaam.
  - `RAW_SONG`: de titel van het nummer.

1. De aangeboden datasets zijn, zoals verwacht, vervuild. Schoon de dataset op zodat elke artiest en combinatie artiest + nummer slechts in één format voorkomt.
2. Pas exploratory data analysis (EDA) toe op de datasets. Wat voor nuttige informatie kun je uit de data halen? Visualiseer deze informatie, bijvoorbeeld door dit te plotten.
3. Bedenk een relevant ML-probleem dat je met deze data kunt oplossen. Welke features kun je hiervoor gebruiken op basis van de EDA? Train een geschikt model dat bij jouw zelf bedachte use case past.
   - Voorbeelden van use cases om je op weg helpen:
     - Hoeveel luisteraars zal een nummer zal hebben op een radio station op een bepaald moment?
     - Recommender systeem: welke nummers zou een luisteraar kunnen waarderen op basis van hun luistergeschiedenis?
4. Als je het model getraind hebt, wil je deze natuurlijk ook kunnen testen met nieuwe data. Maak een API waarmee je het model kan infereren.

Wij worden ook graag verrast, hoe ROCK jij deze dataset?

## Beoordeling

De focus van deze hele exercitie ligt op de functionaliteit en de onderbouwing van je keuzes. Daarom ontvangen we graag ook vooraf toelichting over bepaalde shortcuts die genomen zijn en een aanpak/architectuur keuze/strategie die je gebruikt hebt. Dit kan je aanleveren door een eigen README te schrijven.

Verder wordt de opdracht beoordeeld op de volgende aspecten:

- Data Quality: Hoe grondig en effectief is de data opgeschoond en voorbereid?
- Exploratory Data Analysis: Zijn de analyses inzichtelijk en relevant?
- Model Training: Hoe zijn de features preprocessed, past het model bij de use case, en zijn de evaluatiemethoden passend?
- Model Inference: Is het mogelijk om het model te testen via de API?
- Code Quality: Is de code leesbaar, gestructureerd en reproduceerbaar?

## Rules

Ondanks dat wij niet van regels en verplichtingen houden, zijn er toch een aantal zaken waar je
rekening mee moet houden:

- Je mag maximaal 4 uur van jouw kostbare tijd aan de casus spenderen. Op deze wijze krijgen wij het meest realistische beeld van jouw skills, vaardigheden en snelheid. Het is overigens geen schande als je het binnen deze tijd niet ‘af’ krijgt! Denk dus goed na over hoe je deze tijd goed kan verdelen. Je kan 4 uur besteden aan alleen het opschonen van de data, maar daarmee demonstreer je niet je ML skills.
- Kwaliteit is in deze beter dan kwantiteit, dus zorg dat hetgeen dat af is ook goed is.
- De resultaten van de opdracht moeten met simpele commands te reproduceren zijn en voorzien zijn van duidelijke instructies hoe dit te doen. Ook moet de API lokaal te gebruiken zijn of je mag linken naar een cloud instantie van de API.
- Je levert de oplossing minimaal 48 uur van te voren aan bij iemand van de Team Rockstars IT Techboard. Doe dat alsjeblieft per mail, met een linkje naar de Git repository en instructies waar je het opgeleverde hebt neergezet. De gegevens van de techboarder worden verstrekt door de Agent die jouw kwalificatietraject begeleidt.
- Na het gesprek volgt er een definitieve GO / NO GO vanuit de Rockstar! Bij een GO ontvang je binnen 24 uur een contractvoorstel vanuit jouw Agent!
