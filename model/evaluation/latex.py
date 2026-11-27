import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

_CONTROL = re.compile(r"\\([a-zA-Z]+|.)")
_ENV = re.compile(r"\\(?:begin|end)\s*\{([^{}]*)\}")
_ALLOWED_ENVIRONMENTS = {
    "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix",
    "array", "cases", "aligned", "alignedat", "gathered", "subarray", "split",
}
_ALLOWED_CONTROLS = set("""
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi
pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega
Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
frac dfrac tfrac binom dbinom tbinom sqrt root of
sum prod coproduct coprod int iint iiint iiiint oint lim limsup liminf injlim projlim varinjlim varprojlim
min max inf sup arg log ln exp sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh coth
dim det gcd hom ker deg Pr mod bmod pmod
left right middle big Big bigg Bigg bigl bigr bigm Bigl Bigr Bigm biggl biggr biggm Biggl Biggr Biggm
langle rangle lvert rvert lVert rVert vert Vert lbrace rbrace lbrack rbrack lceil rceil lfloor rfloor
quad qquad enspace thinspace negthinspace negmedspace negthickspace medspace thickspace
mathbb mathcal mathfrak mathrm mathit mathsf mathtt mathbf mathscr boldsymbol bm
text textnormal textrm textbf textit operatorname
overline underline widehat widetilde tilde hat bar dot ddot vec overrightarrow overleftarrow
overbrace underbrace overset underset stackrel substack
partial nabla infty emptyset varnothing
in notin ni not contains subset subseteq subsetneq supset supseteq supsetneq
cup cap bigcup bigcap sqcup bigsqcup setminus smallsetminus
land lor lnot neg wedge vee bigwedge bigvee forall exists nexists
vdash dashv models vDash Vdash Vvdash nvdash nvDash nVdash nVDash
times cdot ast star circ bullet diamond div pm mp
oplus ominus otimes oslash odot bigoplus bigotimes
le leq ge geq neq ne equiv approx sim simeq cong propto asymp ll gg
parallel nparallel perp mid nmid
to mapsto gets rightarrow longrightarrow leftarrow longleftarrow leftrightarrow longleftrightarrow
Rightarrow Longrightarrow Leftarrow Longleftarrow Leftrightarrow Longleftrightarrow iff implies impliedby
uparrow downarrow updownarrow Uparrow Downarrow Updownarrow hookrightarrow hookleftarrow
twoheadrightarrow twoheadleftarrow xrightarrow xleftarrow
rightharpoonup rightharpoondown leftharpoonup leftharpoondown rightleftharpoons
ldots cdots vdots ddots dots ell hbar imath jmath aleph Re Im
begin end limits nolimits displaylimits nonumber notag mathop mathbin mathrel mathord
displaystyle textstyle scriptstyle scriptscriptstyle
colon angle triangle triangleq sqsubseteq sqsupseteq Box square check prime complement
dagger ddagger boxed multicolumn phantom vphantom hphantom smashes smash hspace vspace
newline cr
""".split()) | set(r"\ {}[]|,;!:%&#_$^~()-+/.")


def safe_fragment(latex):
    if not latex or len(latex) > 4096 or "^^" in latex:
        return False
    if any(char in latex for char in r"%#$"):
        if re.search(r"(?<!\\)[%#$]", latex):
            return False
    return all(item in _ALLOWED_ENVIRONMENTS for item in _ENV.findall(latex)) and all(
        control in _ALLOWED_CONTROLS for control in _CONTROL.findall(latex)
    )


def compile_formulas(formulas, executable="pdflatex"):
    results = dict.fromkeys(formulas, False)
    candidates = [formula for formula in results if safe_fragment(formula)]
    if not candidates:
        return results
    with TemporaryDirectory(prefix="math2tex-latex-") as scratch:
        root = Path(scratch)
        source = root / "formulas.tex"

        def check(batch):
            lines = [r"\documentclass{article}", r"\usepackage[T1,T2A]{fontenc}",
                     r"\usepackage{amsmath,amssymb,mathrsfs,bm}", r"\setcounter{MaxMatrixCols}{30}",
                     r"\begin{document}"]
            for index, formula in enumerate(batch):
                lines.extend((rf"\typeout{{FORMULA-{index}}}", r"\[", formula, r"\]"))
            lines.append(r"\end{document}")
            source.write_text("\n".join(lines), encoding="utf-8")
            try:
                completed = subprocess.run(
                    [executable, "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", source.name],
                    cwd=root, capture_output=True, timeout=25,
                )
                passed = completed.returncode == 0
            except subprocess.TimeoutExpired:
                passed = False
            if passed:
                results.update(dict.fromkeys(batch, True))
            elif len(batch) > 1:
                middle = len(batch) // 2
                check(batch[:middle])
                check(batch[middle:])

        for start in range(0, len(candidates), 128):
            check(candidates[start:start + 128])
    return results
