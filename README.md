# Embedding
## Table of contents
- [Embedding](#embedding)
  - [Table of contents](#table-of-contents)
  - [About](#about)
  - [Prerequisites](#prerequisites)
  - [Functionalities](#functionalities)
    - [embed\_rg](#embed_rg)
      - [Parameter](#parameter)
      - [Rückgabe](#rückgabe)
    - [embed\_sentences](#embed_sentences)
      - [Parameter](#parameter-1)
      - [Rückgabe](#rückgabe-1)
    - [retrieve\_top\_examples](#retrieve_top_examples)
      - [Parameter](#parameter-2)
      - [Rückgabe](#rückgabe-2)
  - [Submodule](#submodule)
  - [Notes](#notes)

## About
In diesem Repository werden die Einträge aus dem Repertorium Germanicum
embedded. Dies kann dazu genutzt werden um nach Einträgen mit hoher
semantischer Ähnlichkeit zu suchen. 

Beispiel: Semantische Ähnlichkeit
Satz 1: 'Ich gehe bei gutem Wetter gerne spazieren.'
Satz 2: 'Bald sind meine Tomaten reif.'
Satz 3: 'Wenn die Sonne scheint bin ich gerne draußen.'
-> Satz 1 und 3 haben eine höhere semantische Übereinstimmung

Die semantische Ähnlichkeit wird in der Regel als Zahl zwischen 0 und 1
dargestellt.
Bei einer Übereinstimmung von 100% (also 1) handelt es sich um zweimal
den gleichen Satz.

Die erstellten Embeddings werden als Dateien im Json Format 
gespeichert. Hierfür werden Einträge aus dem RG_data Repository 
erweitert.

## Prerequisites
Es wird eine Python Installation benötigt.

Klone das Repository auf dein lokales Gerät und führe die setup_env.bat
Datei aus um eine virtuelle Umgebung zu erstellen und in dieser die
benötigten Pakete zu installieren.
Je nach Python Installation muss in der bat Datei eventuell 'py' durch
'python' oder 'py3' ersetzt werden.

Step by Step Erklärung:
1. Clone this repository to your local device.  
   **Alternatively:** If you don't have Git installed, download the project as a .zip file and extract all data into a folder.
3. [Create and activate a virtual environment](https://github.com/HisQu/.github-private/blob/Datenflix007-patch-1/coding-practices/pythonVenv.md) in your project folder.
4. [Initialize your submodules](https://github.com/HisQu/.github-private/tree/Datenflix007-patch-1/git-guide#2-submodules)
5. [Install all required python packages](https://github.com/HisQu/.github-private/blob/Datenflix007-patch-1/coding-practices/pythonRequiermentsText.md) using `pip install -r requirements.txt` in your source path.

## Functionalities
### embed_rg
Embedded die Regesten mit den Nummern in space mithilfe des
eingegebenen Models. Das Ergebnis wird in './RG_embedded' 
gespeichert. 
    
Falls Regesten bereits eingebettet wurden, wird das Embedding nicht
erneut berechnet.
    
#### Parameter
- space:    list[int]
            Liste der Nummern der einzubetenden Regesten. Umfasst, 
            wenn nicht anders angegeben alle Regesten
- model:    str
            Das zu verwendete Embedding Model.
- resolved: bool
            Falls True, wird die Version der Regesten mit
            aufgelösten Abkürzungen verwendet
    
#### Rückgabe
Es gibt keine Rückgabe aus der Funktion, aber es wird ein json Dok
an der Stelle './RG_embedded' erstellt, dass die Regesten aus
space enthält. Zu jedem Eintrag in einer Regeste wird ein Feld
'embedding': [float, float, ...] hinzugefügt.

### embed_sentences
Embedded die eingegebenen Sätze mithilfe des gegebenen Models
    
#### Parameter
- input:    list[str]
            Liste der einzubetenden Beispiele
- model:    str
            Das zu verwendende Embedding Modell
    
#### Rückgabe
Ein Dictionary, dass die Beispiele mit den zugehörigen Embeddings
enthält. Die Vektoren sind auf Länge 1 normalisiert
0 <= i <= len(input)
dict{
	i: {
	'text': input[i],
  'embedding': [float, float, ...]
	}
}

### retrieve_top_examples
Bestimmt für jedes der Beispiele die n ähnlichsten Sätze aus dem
Suchraum
    
Sollte der angegebene search space schon mit dem zugehörigen Modell
embedded worden sein wird er nicht erneut eingebettet.
Die eingebetteten Regesten werden in './RG_embedded' abgelegt
    
Die Ähnlichkeiten der Treffer werden mithilfe cosine_similarity
bestimmt und als Zahl zwischen 0 und 1 dargestellt.
Je höher die Zahl, desto höher die Ähnlichkeit.
    
#### Parameter
- input     Liste der einzubetenden Beispiele
- space:    Liste der Nummern der einzubetenden Regesten. Umfasst, 
            wenn nicht anders angegeben alle Regesten
- model:    Das zu verwendete Embedding Model.
- n:        Anzahl der angezeigten Treffer
- resolved: Falls True, wird die Version der Regesten mit
            aufgelösten Abkürzungen verwendet
    
#### Rückgabe
Pandas Datenstruktur in der die n wichtigsten Treffer jedes Satzes
des Inputs stehen

## Submodule
This repository uses the RG_data repository which transforms the raw
data to json files
## Notes
This repository is still a work in progress.
