//! Deterministic infix expression & condition parser for `specs/domains/*.toml`.
//!
//! Supports all 14 `ExprIR` and 6 `CondIR` variants and guarantees that symbol `e`
//! always resolves to `physics.elementary_charge` (never Euler's number).

use crate::ir::{CmpOp, CondIR, ExprIR, UnaryFn};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Ident(String),
    Int(i64),
    Float(f64),
    Plus,
    Minus,
    Star,
    Slash,
    Power,
    LParen,
    RParen,
    Comma,
    Amp,
    Pipe,
    Tilde,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    Ne,
    Eof,
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut out = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Token::Ident(input[start..i].to_string()));
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            let mut is_float = false;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < n && bytes[i] == b'.' {
                is_float = true;
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                // Scientific notation only if followed by optional +/- and digit
                let mut j = i + 1;
                if j < n && (bytes[j] == b'+' || bytes[j] == b'-') {
                    j += 1;
                }
                if j < n && bytes[j].is_ascii_digit() {
                    is_float = true;
                    i = j + 1;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let slice = &input[start..i];
            if is_float {
                let v: f64 = slice
                    .parse()
                    .map_err(|e| format!("bad float literal {slice:?}: {e}"))?;
                out.push(Token::Float(v));
            } else {
                match slice.parse::<i64>() {
                    Ok(v) => out.push(Token::Int(v)),
                    Err(_) => {
                        let v: f64 = slice
                            .parse()
                            .map_err(|e| format!("bad numeric literal {slice:?}: {e}"))?;
                        out.push(Token::Float(v));
                    }
                }
            }
            continue;
        }

        match b {
            b'+' => {
                out.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                if i + 1 < n && bytes[i + 1] == b'*' {
                    out.push(Token::Power);
                    i += 2;
                } else {
                    out.push(Token::Star);
                    i += 1;
                }
            }
            b'/' => {
                out.push(Token::Slash);
                i += 1;
            }
            b'(' => {
                out.push(Token::LParen);
                i += 1;
            }
            b')' => {
                out.push(Token::RParen);
                i += 1;
            }
            b',' => {
                out.push(Token::Comma);
                i += 1;
            }
            b'&' => {
                out.push(Token::Amp);
                i += 1;
            }
            b'|' => {
                out.push(Token::Pipe);
                i += 1;
            }
            b'~' => {
                out.push(Token::Tilde);
                i += 1;
            }
            b'<' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    out.push(Token::Le);
                    i += 2;
                } else {
                    out.push(Token::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    out.push(Token::Ge);
                    i += 2;
                } else {
                    out.push(Token::Gt);
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    out.push(Token::EqEq);
                    i += 2;
                } else {
                    return Err(format!("unexpected '=' at byte {i} in {input:?}"));
                }
            }
            b'!' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    out.push(Token::Ne);
                    i += 2;
                } else {
                    return Err(format!("unexpected '!' at byte {i} in {input:?}"));
                }
            }
            _ => {
                return Err(format!(
                    "unexpected character {:?} at byte {i} in {input:?}",
                    b as char
                ));
            }
        }
    }
    out.push(Token::Eof);
    Ok(out)
}

struct Parser<'a> {
    tokens: Vec<Token>,
    pos: usize,
    sym_to_id: &'a HashMap<String, u32>,
    allow_unknown_symbols: bool,
}

impl<'a> Parser<'a> {
    fn new(
        tokens: Vec<Token>,
        sym_to_id: &'a HashMap<String, u32>,
        allow_unknown_symbols: bool,
    ) -> Self {
        Self {
            tokens,
            pos: 0,
            sym_to_id,
            allow_unknown_symbols,
        }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn bump(&mut self) -> Token {
        let tok = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &Token) -> Result<(), String> {
        let got = self.bump();
        if &got == expected {
            Ok(())
        } else {
            Err(format!("expected {expected:?}, got {got:?}"))
        }
    }

    // ---- Condition grammar ----
    // cond := or_expr
    // or_expr := and_expr ('|' and_expr)*
    // and_expr := not_expr ('&' not_expr)*
    // not_expr := '~' not_expr | cond_atom
    // cond_atom := 'True'|'true'|'False'|'false' | 'And'(...) | 'Or'(...) | 'Not'(...)
    //            | 'Eq'(expr, expr) | 'Ne'(expr, expr)
    //            | '(' cond ')'  (when parenthesized expression is a condition)
    //            | expr (cmp_op expr)

    fn parse_cond(&mut self) -> Result<CondIR, String> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<CondIR, String> {
        let mut args = vec![self.parse_and()?];
        while matches!(self.peek(), Token::Pipe) {
            self.bump();
            args.push(self.parse_and()?);
        }
        if args.len() == 1 {
            Ok(args.pop().unwrap())
        } else {
            Ok(CondIR::Or { args })
        }
    }

    fn parse_and(&mut self) -> Result<CondIR, String> {
        let mut args = vec![self.parse_not()?];
        while matches!(self.peek(), Token::Amp) {
            self.bump();
            args.push(self.parse_not()?);
        }
        if args.len() == 1 {
            Ok(args.pop().unwrap())
        } else {
            Ok(CondIR::And { args })
        }
    }

    fn parse_not(&mut self) -> Result<CondIR, String> {
        if matches!(self.peek(), Token::Tilde) {
            self.bump();
            let inner = self.parse_not()?;
            return Ok(CondIR::Not {
                arg: Box::new(inner),
            });
        }
        self.parse_cond_atom()
    }

    fn parse_cond_atom(&mut self) -> Result<CondIR, String> {
        if let Token::Ident(name) = self.peek().clone() {
            match name.as_str() {
                "True" | "true" => {
                    self.bump();
                    return Ok(CondIR::True);
                }
                "False" | "false" => {
                    self.bump();
                    return Ok(CondIR::False);
                }
                "And" if matches!(self.tokens.get(self.pos + 1), Some(Token::LParen)) => {
                    self.bump();
                    self.bump();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Token::RParen) {
                        loop {
                            args.push(self.parse_cond()?);
                            if matches!(self.peek(), Token::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Token::RParen)?;
                    return Ok(CondIR::And { args });
                }
                "Or" if matches!(self.tokens.get(self.pos + 1), Some(Token::LParen)) => {
                    self.bump();
                    self.bump();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Token::RParen) {
                        loop {
                            args.push(self.parse_cond()?);
                            if matches!(self.peek(), Token::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Token::RParen)?;
                    return Ok(CondIR::Or { args });
                }
                "Not" if matches!(self.tokens.get(self.pos + 1), Some(Token::LParen)) => {
                    self.bump();
                    self.bump();
                    let arg = self.parse_cond()?;
                    self.expect(&Token::RParen)?;
                    return Ok(CondIR::Not { arg: Box::new(arg) });
                }
                "Eq" if matches!(self.tokens.get(self.pos + 1), Some(Token::LParen)) => {
                    self.bump();
                    self.bump();
                    let lhs = self.parse_expr()?;
                    self.expect(&Token::Comma)?;
                    let rhs = self.parse_expr()?;
                    self.expect(&Token::RParen)?;
                    return Ok(CondIR::Cmp {
                        cmp: CmpOp::Eq,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    });
                }
                "Ne" if matches!(self.tokens.get(self.pos + 1), Some(Token::LParen)) => {
                    self.bump();
                    self.bump();
                    let lhs = self.parse_expr()?;
                    self.expect(&Token::Comma)?;
                    let rhs = self.parse_expr()?;
                    self.expect(&Token::RParen)?;
                    return Ok(CondIR::Cmp {
                        cmp: CmpOp::Ne,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    });
                }
                _ => {}
            }
        }

        // Speculative parenthesized condition: `(a > 0) & (b > 0)` vs `(a + b) > 0`
        if matches!(self.peek(), Token::LParen) {
            let saved = self.pos;
            self.bump();
            if let Ok(cond) = self.parse_cond() {
                if matches!(self.peek(), Token::RParen) {
                    self.bump();
                    // Check if followed by arithmetic or comparison op — if so, backtrack and parse as expr cmp expr
                    if !matches!(
                        self.peek(),
                        Token::Plus
                            | Token::Minus
                            | Token::Star
                            | Token::Slash
                            | Token::Power
                            | Token::Lt
                            | Token::Le
                            | Token::Gt
                            | Token::Ge
                            | Token::EqEq
                            | Token::Ne
                    ) {
                        return Ok(cond);
                    }
                }
            }
            self.pos = saved;
        }

        let lhs = self.parse_expr()?;
        let cmp = match self.peek() {
            Token::Lt => CmpOp::Lt,
            Token::Le => CmpOp::Le,
            Token::Gt => CmpOp::Gt,
            Token::Ge => CmpOp::Ge,
            Token::EqEq => CmpOp::Eq,
            Token::Ne => CmpOp::Ne,
            other => {
                return Err(format!(
                    "expected comparison operator after expression in condition, got {other:?}"
                ));
            }
        };
        self.bump();
        let rhs = self.parse_expr()?;
        Ok(CondIR::Cmp {
            cmp,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        })
    }

    // ---- Expression grammar ----
    // expr := add
    // add := mul (('+' | '-') mul)*
    // mul := unary (('*' | '/') unary)*
    // unary := ('+' | '-') unary | pow
    // pow := primary ('**' unary)?
    // primary := Int | Float | 'pi' | 'oo' | call | symbol | '(' expr ')'

    fn parse_expr(&mut self) -> Result<ExprIR, String> {
        self.parse_add()
    }

    fn parse_add(&mut self) -> Result<ExprIR, String> {
        let mut terms = vec![self.parse_mul()?];
        loop {
            match self.peek() {
                Token::Plus => {
                    self.bump();
                    terms.push(self.parse_mul()?);
                }
                Token::Minus => {
                    self.bump();
                    let rhs = self.parse_mul()?;
                    terms.push(negate_expr(rhs));
                }
                _ => break,
            }
        }
        if terms.len() == 1 {
            Ok(terms.pop().unwrap())
        } else {
            Ok(ExprIR::Add { args: terms })
        }
    }

    fn parse_mul(&mut self) -> Result<ExprIR, String> {
        let first = self.parse_unary()?;
        let mut factors = vec![first];
        loop {
            match self.peek() {
                Token::Star => {
                    self.bump();
                    factors.push(self.parse_unary()?);
                }
                Token::Slash => {
                    self.bump();
                    let denom = self.parse_unary()?;
                    // Fold Int / Int into exact Rat when numerator is a single Int (e.g. 1/2 -> Rat(1,2))
                    if factors.len() == 1 {
                        if let (ExprIR::Int { v: p }, ExprIR::Int { v: q }) = (&factors[0], &denom) {
                            if *q != 0 {
                                let g = gcd(p.abs(), q.abs());
                                let (np, nq) = if *q < 0 {
                                    (-*p / g, -*q / g)
                                } else {
                                    (*p / g, *q / g)
                                };
                                factors[0] = if nq == 1 {
                                    ExprIR::Int { v: np }
                                } else {
                                    ExprIR::Rat { p: np, q: nq }
                                };
                                continue;
                            }
                        }
                    }
                    factors.push(ExprIR::Pow {
                        base: Box::new(denom),
                        exp: Box::new(ExprIR::Int { v: -1 }),
                    });
                }
                _ => break,
            }
        }
        if factors.len() == 1 {
            Ok(factors.pop().unwrap())
        } else {
            Ok(ExprIR::Mul { args: factors })
        }
    }

    fn parse_unary(&mut self) -> Result<ExprIR, String> {
        match self.peek() {
            Token::Plus => {
                self.bump();
                self.parse_unary()
            }
            Token::Minus => {
                self.bump();
                let inner = self.parse_unary()?;
                Ok(negate_expr(inner))
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<ExprIR, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Token::Power) {
            self.bump();
            let exp = self.parse_unary()?;
            Ok(ExprIR::Pow {
                base: Box::new(base),
                exp: Box::new(exp),
            })
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<ExprIR, String> {
        match self.bump() {
            Token::Int(v) => Ok(ExprIR::Int { v }),
            Token::Float(v) => Ok(ExprIR::Float { v }),
            Token::LParen => {
                let inner = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                Ok(inner)
            }
            Token::Ident(name) => {
                if matches!(self.peek(), Token::LParen) {
                    return self.parse_call(&name);
                }
                match name.as_str() {
                    "pi" => Ok(ExprIR::Pi),
                    "oo" => Ok(ExprIR::Inf),
                    _ => {
                        if let Some(&id) = self.sym_to_id.get(&name) {
                            Ok(ExprIR::Var { id })
                        } else if self.allow_unknown_symbols {
                            let prefix = if name.starts_with('_') {
                                format!("dummy:{}", name.trim_start_matches('_'))
                            } else {
                                format!("symbol:{name}")
                            };
                            Ok(ExprIR::Opaque {
                                fn_name: prefix,
                                args: Vec::new(),
                            })
                        } else {
                            Err(format!("unknown symbol {name:?}"))
                        }
                    }
                }
            }
            other => Err(format!("unexpected token {other:?} in expression")),
        }
    }

    fn parse_call(&mut self, name: &str) -> Result<ExprIR, String> {
        self.expect(&Token::LParen)?;
        if name == "Piecewise" {
            let mut branches = Vec::new();
            if !matches!(self.peek(), Token::RParen) {
                loop {
                    self.expect(&Token::LParen)?;
                    let branch_expr = self.parse_expr()?;
                    self.expect(&Token::Comma)?;
                    let branch_cond = self.parse_cond()?;
                    self.expect(&Token::RParen)?;
                    branches.push((branch_expr, branch_cond));
                    if matches!(self.peek(), Token::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&Token::RParen)?;
            return Ok(ExprIR::Piecewise { branches });
        }

        let mut args = Vec::new();
        if !matches!(self.peek(), Token::RParen) {
            loop {
                args.push(self.parse_expr()?);
                if matches!(self.peek(), Token::Comma) {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&Token::RParen)?;

        match name {
            "Min" => Ok(ExprIR::Min { args }),
            "Max" => Ok(ExprIR::Max { args }),
            "log" if args.len() == 2 => {
                let base = args.pop().unwrap();
                let x = args.pop().unwrap();
                Ok(ExprIR::Mul {
                    args: vec![
                        ExprIR::Unary {
                            fn_name: UnaryFn::Ln,
                            arg: Box::new(x),
                        },
                        ExprIR::Pow {
                            base: Box::new(ExprIR::Unary {
                                fn_name: UnaryFn::Ln,
                                arg: Box::new(base),
                            }),
                            exp: Box::new(ExprIR::Int { v: -1 }),
                        },
                    ],
                })
            }
            "sqrt" if args.len() == 1 => Ok(ExprIR::Pow {
                base: Box::new(args.pop().unwrap()),
                exp: Box::new(ExprIR::Rat { p: 1, q: 2 }),
            }),
            _ => {
                let unary = match name {
                    "exp" => Some(UnaryFn::Exp),
                    "log" | "ln" => Some(UnaryFn::Ln),
                    "floor" => Some(UnaryFn::Floor),
                    "ceiling" | "ceil" => Some(UnaryFn::Ceil),
                    "Abs" | "abs" => Some(UnaryFn::Abs),
                    "erf" => Some(UnaryFn::Erf),
                    "sign" => Some(UnaryFn::Sign),
                    "cos" => Some(UnaryFn::Cos),
                    "sin" => Some(UnaryFn::Sin),
                    _ => None,
                };
                if let (Some(fn_name), true) = (unary, args.len() == 1) {
                    Ok(ExprIR::Unary {
                        fn_name,
                        arg: Box::new(args.pop().unwrap()),
                    })
                } else {
                    Ok(ExprIR::Opaque {
                        fn_name: name.to_string(),
                        args,
                    })
                }
            }
        }
    }
}

fn negate_expr(e: ExprIR) -> ExprIR {
    match e {
        ExprIR::Int { v } => ExprIR::Int { v: -v },
        ExprIR::Rat { p, q } => ExprIR::Rat { p: -p, q },
        ExprIR::Float { v } => ExprIR::Float { v: -v },
        other => ExprIR::Mul {
            args: vec![ExprIR::Int { v: -1 }, other],
        },
    }
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

pub fn parse_expr_ir(
    input: &str,
    sym_to_id: &HashMap<String, u32>,
    allow_unknown_symbols: bool,
) -> Result<ExprIR, String> {
    let tokens = tokenize(input)?;
    let mut parser = Parser::new(tokens, sym_to_id, allow_unknown_symbols);
    let expr = parser.parse_expr()?;
    if !matches!(parser.peek(), Token::Eof) {
        return Err(format!(
            "trailing token {:?} in expression {input:?}",
            parser.peek()
        ));
    }
    Ok(expr)
}

pub fn parse_cond_ir(
    input: &str,
    sym_to_id: &HashMap<String, u32>,
    allow_unknown_symbols: bool,
) -> Result<CondIR, String> {
    let tokens = tokenize(input)?;
    let mut parser = Parser::new(tokens, sym_to_id, allow_unknown_symbols);
    let cond = parser.parse_cond()?;
    if !matches!(parser.peek(), Token::Eof) {
        return Err(format!(
            "trailing token {:?} in condition {input:?}",
            parser.peek()
        ));
    }
    Ok(cond)
}

/// Deterministic LaTeX renderer for `ExprIR` (used by `compile_specs` so `specs/` needs no SymPy).
pub fn expr_to_latex(expr: &ExprIR, id_to_sym: &[String]) -> String {
    match expr {
        ExprIR::Int { v } => v.to_string(),
        ExprIR::Rat { p, q } => format!("\\frac{{{p}}}{{{q}}}"),
        ExprIR::Float { v } => format!("{v}"),
        ExprIR::Pi => "\\pi".to_string(),
        ExprIR::Inf => "\\infty".to_string(),
        ExprIR::Var { id } => format_symbol_latex(&id_to_sym[*id as usize]),
        ExprIR::Add { args } => {
            let mut out = String::new();
            for (i, a) in args.iter().enumerate() {
                let s = expr_to_latex(a, id_to_sym);
                if i == 0 {
                    out.push_str(&s);
                } else if let Some(rest) = s.strip_prefix('-') {
                    out.push_str(" - ");
                    out.push_str(rest.trim_start());
                } else {
                    out.push_str(" + ");
                    out.push_str(&s);
                }
            }
            out
        }
        ExprIR::Mul { args } => {
            let mut neg = false;
            let mut num = Vec::new();
            let mut den = Vec::new();
            for a in args {
                match a {
                    ExprIR::Int { v: -1 } => {
                        neg = !neg;
                    }
                    ExprIR::Pow { base, exp } => match exp.as_ref() {
                        ExprIR::Int { v: -1 } => den.push(expr_to_latex(base, id_to_sym)),
                        ExprIR::Int { v } if *v < -1 => {
                            let pos = -v;
                            den.push(format!("{}^{{{pos}}}", parens_if_add(base, id_to_sym)));
                        }
                        _ => num.push(parens_if_add(a, id_to_sym)),
                    },
                    _ => num.push(parens_if_add(a, id_to_sym)),
                }
            }
            let prefix = if neg { "-" } else { "" };
            let num_s = if num.is_empty() {
                "1".to_string()
            } else {
                num.join(" ")
            };
            if den.is_empty() {
                format!("{prefix}{num_s}")
            } else {
                format!("{prefix}\\frac{{{num_s}}}{{{}}}", den.join(" "))
            }
        }
        ExprIR::Pow { base, exp } => match exp.as_ref() {
            ExprIR::Rat { p: 1, q: 2 } => format!("\\sqrt{{{}}}", expr_to_latex(base, id_to_sym)),
            ExprIR::Int { v: -1 } => format!("\\frac{{1}}{{{}}}", expr_to_latex(base, id_to_sym)),
            _ => format!(
                "{}^{{{}}}",
                parens_if_add(base, id_to_sym),
                expr_to_latex(exp, id_to_sym)
            ),
        },
        ExprIR::Unary { fn_name, arg } => {
            let inner = expr_to_latex(arg, id_to_sym);
            match fn_name {
                UnaryFn::Exp => format!("e^{{{inner}}}"),
                UnaryFn::Ln => format!("\\log{{\\left({inner}\\right)}}"),
                UnaryFn::Sqrt => format!("\\sqrt{{{inner}}}"),
                UnaryFn::Floor => format!("\\left\\lfloor {inner} \\right\\rfloor"),
                UnaryFn::Ceil => format!("\\left\\lceil {inner} \\right\\rceil"),
                UnaryFn::Abs => format!("\\left|{inner}\\right|"),
                UnaryFn::Erf => format!("\\operatorname{{erf}}{{\\left({inner}\\right)}}"),
                UnaryFn::Sign => format!("\\operatorname{{sign}}{{\\left({inner}\\right)}}"),
                UnaryFn::Cos => format!("\\cos{{\\left({inner}\\right)}}"),
                UnaryFn::Sin => format!("\\sin{{\\left({inner}\\right)}}"),
                UnaryFn::Neg => format!("-{inner}"),
            }
        }
        ExprIR::Min { args } => {
            let inner: Vec<String> = args.iter().map(|a| expr_to_latex(a, id_to_sym)).collect();
            format!("\\min\\left({}\\right)", inner.join(", "))
        }
        ExprIR::Max { args } => {
            let inner: Vec<String> = args.iter().map(|a| expr_to_latex(a, id_to_sym)).collect();
            format!("\\max\\left({}\\right)", inner.join(", "))
        }
        ExprIR::Piecewise { branches } => {
            let rows: Vec<String> = branches
                .iter()
                .map(|(e, c)| {
                    let es = expr_to_latex(e, id_to_sym);
                    match c {
                        CondIR::True => format!("{es} & \\text{{otherwise}}"),
                        _ => format!("{es} & \\text{{for }} {}", cond_to_latex(c, id_to_sym)),
                    }
                })
                .collect();
            format!("\\begin{{cases}} {} \\end{{cases}}", rows.join(" \\\\ "))
        }
        ExprIR::Opaque { fn_name, args } => {
            if args.is_empty() {
                fn_name
                    .strip_prefix("symbol:")
                    .or_else(|| fn_name.strip_prefix("dummy:"))
                    .unwrap_or(fn_name)
                    .to_string()
            } else {
                let inner: Vec<String> = args.iter().map(|a| expr_to_latex(a, id_to_sym)).collect();
                format!(
                    "\\operatorname{{{fn_name}}}\\left({}\\right)",
                    inner.join(", ")
                )
            }
        }
    }
}

pub fn cond_to_latex(cond: &CondIR, id_to_sym: &[String]) -> String {
    match cond {
        CondIR::True => "\\text{True}".to_string(),
        CondIR::False => "\\text{False}".to_string(),
        CondIR::Cmp { cmp, lhs, rhs } => {
            let op = match cmp {
                CmpOp::Lt => "<",
                CmpOp::Le => "\\leq",
                CmpOp::Gt => ">",
                CmpOp::Ge => "\\geq",
                CmpOp::Eq => "=",
                CmpOp::Ne => "\\neq",
            };
            format!(
                "{} {op} {}",
                expr_to_latex(lhs, id_to_sym),
                expr_to_latex(rhs, id_to_sym)
            )
        }
        CondIR::And { args } => args
            .iter()
            .map(|a| cond_to_latex(a, id_to_sym))
            .collect::<Vec<_>>()
            .join(" \\wedge "),
        CondIR::Or { args } => args
            .iter()
            .map(|a| cond_to_latex(a, id_to_sym))
            .collect::<Vec<_>>()
            .join(" \\vee "),
        CondIR::Not { arg } => format!("\\neg ({})", cond_to_latex(arg, id_to_sym)),
    }
}

fn parens_if_add(e: &ExprIR, id_to_sym: &[String]) -> String {
    let s = expr_to_latex(e, id_to_sym);
    if matches!(e, ExprIR::Add { .. }) {
        format!("\\left({s}\\right)")
    } else {
        s
    }
}

fn format_symbol_latex(sym: &str) -> String {
    if let Some((head, tail)) = sym.split_once('_') {
        let head_ltx = match head {
            "alpha" | "beta" | "gamma" | "delta" | "epsilon" | "eta" | "theta" | "lambda"
            | "mu" | "nu" | "xi" | "pi" | "rho" | "sigma" | "tau" | "phi" | "chi" | "psi"
            | "omega" | "Delta" | "Gamma" | "Lambda" | "Sigma" | "Omega" => {
                format!("\\{head}")
            }
            _ => head.to_string(),
        };
        format!("{head_ltx}_{{{}}}", tail.replace('_', " "))
    } else {
        sym.to_string()
    }
}
